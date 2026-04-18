import copy
import numpy as np
import time, math
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from utils.data_pre_process import load_partition, DatasetSplit
from utils.model_utils import model_setup
from utils.log_utils import set_log_path
from test import test, test_vit, test_sst2, test_qqp, test_qnli, test_ledgar, test_belebele

from ...solver.local_solver import LocalUpdate
from ...solver.global_aggregator import average, average_lora, average_lora_depthfl, weighted_average_lora_depthfl, dynamic_history_average_lora_depthfl
import gc
from fractions import Fraction
import re
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
from transformers.tokenization_utils_base import PreTrainedTokenizerBase, PaddingStrategy
from typing import Optional, Union
from dataclasses import dataclass
from utils.fim_calculator import FIMCalculator
import torch.distributed as dist
import threading
import random

gpu_lock = threading.Lock()

def vit_collate_fn(examples):
    pixel_values = torch.stack([example[2] for example in examples])
    labels = torch.tensor([example[1] for example in examples])
    return {"pixel_values": pixel_values, "labels": labels}

def test_collate_fn(examples):
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    if 'label' in examples[0]:
        labels = torch.tensor([example["label"] for example in examples])
    else:
        labels = torch.tensor([example["fine_label"] for example in examples])
    return {"pixel_values": pixel_values, "labels": labels}

@dataclass
class DataCollatorForMultipleChoice:
    """
    Data collator that will dynamically pad the inputs for multiple choice received.
    """

    tokenizer: PreTrainedTokenizerBase
    padding: Union[bool, str, PaddingStrategy] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features):
        label_name = "correct_answer_num"
        labels = [torch.tensor(int(feature[label_name])-1) for feature in features]
        batch_size = len(features)
        num_choices = len(features[0]["input_ids"])

        flattened_features = [
            [{k: v[i] for k, v in feature.items() if k in ['input_ids', 'token_type_ids', 'attention_mask']} for i in range(num_choices)] for feature in features
        ]
        flattened_features = sum(flattened_features, [])

        batch = self.tokenizer.pad(
            flattened_features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )

        batch = {k: v.view(batch_size, num_choices, -1) for k, v in batch.items()}
        batch["labels"] = torch.tensor(labels, dtype=torch.int64)
        return batch

def get_static_dynamic_activation(model, args):
    if model.active_peft_config.base_model_name_or_path == 'bert-base-uncased':
        rank = 16
        batch_size = 8
        element_Size = 4
        sequence_size = 197
        hidden_size = 768
        static_activation_perL = (9 * batch_size * sequence_size * hidden_size + 2 * batch_size * sequence_size * sequence_size) * element_Size / (10**6)
        dynamic_activation_perL = (2 * batch_size * sequence_size * hidden_size + 2 * batch_size * sequence_size * rank) * element_Size / (10**6)
    elif model.active_peft_config.base_model_name_or_path == 'google/vit-base-patch16-224-in21k':
        rank = 16
        batch_size = 8
        element_Size = 4
        sequence_size = 197
        hidden_size = 768
        static_activation_perL = (9 * batch_size * sequence_size * hidden_size + 2 * batch_size * sequence_size * sequence_size) * element_Size / (10**6)
        dynamic_activation_perL = (2 * batch_size * sequence_size * hidden_size + 2 * batch_size * sequence_size * rank) * element_Size / (10**6)
    else:
        raise Exception('currently do not support this type of model')
    return {'static':static_activation_perL, 'dynamic':dynamic_activation_perL}

def get_memory_upper_bound(model, args):
    static_activation_perL = get_static_dynamic_activation(model, args)['static']
    dynamic_activation_perL = get_static_dynamic_activation(model, args)['dynamic']
    param_memory = sum(p.numel() * p.element_size() for p in model.parameters()) / (10**6)
    optimizer_memory = 3 * sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad) / (10**6)
    return {
        '3-layer': ((dynamic_activation_perL*3 + static_activation_perL*args.lora_layer + param_memory + optimizer_memory/args.lora_layer*3) + (dynamic_activation_perL*3 + static_activation_perL*3 + param_memory + optimizer_memory/args.lora_layer*3))/2,
        '6-layer': ((dynamic_activation_perL*6 + static_activation_perL*args.lora_layer + param_memory + optimizer_memory/args.lora_layer*6) + (dynamic_activation_perL*6 + static_activation_perL*6 + param_memory + optimizer_memory/args.lora_layer*6))/2,
        '8-layer': ((dynamic_activation_perL*8 + static_activation_perL*args.lora_layer + param_memory + optimizer_memory/args.lora_layer*8) + (dynamic_activation_perL*8 + static_activation_perL*8 + param_memory + optimizer_memory/args.lora_layer*8))/2,
        '9-layer': ((dynamic_activation_perL*9 + static_activation_perL*args.lora_layer + param_memory + optimizer_memory/args.lora_layer*9) + (dynamic_activation_perL*9 + static_activation_perL*9 + param_memory + optimizer_memory/args.lora_layer*9))/2,
        '10-layer': ((dynamic_activation_perL*10 + static_activation_perL*args.lora_layer + param_memory + optimizer_memory/args.lora_layer*10) + (dynamic_activation_perL*10 + static_activation_perL*10 + param_memory + optimizer_memory/args.lora_layer*10))/2,
        '12-layer': ((dynamic_activation_perL*12 + static_activation_perL*args.lora_layer + param_memory + optimizer_memory/args.lora_layer*12) + (dynamic_activation_perL*12 + static_activation_perL*12 + param_memory + optimizer_memory/args.lora_layer*12))/2,
        '16-layer': ((dynamic_activation_perL*16 + static_activation_perL*args.lora_layer + param_memory + optimizer_memory/args.lora_layer*16) + (dynamic_activation_perL*16 + static_activation_perL*16 + param_memory + optimizer_memory/args.lora_layer*16))/2,
        '18-layer': ((dynamic_activation_perL*18 + static_activation_perL*args.lora_layer + param_memory + optimizer_memory/args.lora_layer*18) + (dynamic_activation_perL*18 + static_activation_perL*18 + param_memory + optimizer_memory/args.lora_layer*18))/2,
        '20-layer': ((dynamic_activation_perL*20 + static_activation_perL*args.lora_layer + param_memory + optimizer_memory/args.lora_layer*20) + (dynamic_activation_perL*20 + static_activation_perL*20 + param_memory + optimizer_memory/args.lora_layer*20))/2,
        '24-layer': ((dynamic_activation_perL*24 + static_activation_perL*args.lora_layer + param_memory + optimizer_memory/args.lora_layer*24) + (dynamic_activation_perL*24 + static_activation_perL*24 + param_memory + optimizer_memory/args.lora_layer*24))/2,
        'param_memory': param_memory,
        'optimizer_memory': optimizer_memory
    }

def dynamic_weight_function(layer_list, static_memory_perL, dynamic_memory_perL, param_memory, optimizer_memory, args):
    weight = [0] * args.lora_layer
    min_layer = args.lora_layer if not layer_list else min(layer_list)
    for index, _ in enumerate(weight):
        before_index = (args.lora_layer - min_layer) * static_memory_perL + len(layer_list) * dynamic_memory_perL + optimizer_memory / args.lora_layer * len(layer_list) + param_memory
        after_index = (args.lora_layer - min([index]+layer_list)) * static_memory_perL + len([index]+layer_list) * dynamic_memory_perL  + optimizer_memory / args.lora_layer * len([index]+layer_list) + param_memory
        weight[index] = after_index - before_index
    return weight, min_max_scaling(weight)

# Greedy dynamic knapsack solver
def greedy_knapsack(values, capacity, static_memory_perL, dynamic_memory_perL, param_memory, optimizer_memory, args):
    num_items = len(values)
    selected_items = []
    total_weight = param_memory
    total_value = 0

    # Track remaining items
    remaining_items = set(range(num_items))

    while remaining_items:
        best_item = None
        best_ratio = -1

        for item in remaining_items:
            dynamic_weight_list, scaled_dynamic_weight_list = dynamic_weight_function(selected_items, static_memory_perL, dynamic_memory_perL, param_memory, optimizer_memory, args)
            dynamic_weight = dynamic_weight_list[item]
            scaled_dynamic_weight = scaled_dynamic_weight_list[item]
            if round(total_weight + dynamic_weight, 5) > round(capacity, 5):
                continue

            value_to_weight_ratio = values[item] / scaled_dynamic_weight
            if value_to_weight_ratio > best_ratio:
                best_ratio = value_to_weight_ratio
                best_item = item

        if best_item is None:
            break

        dynamic_weight_list, _ = dynamic_weight_function(selected_items, static_memory_perL, dynamic_memory_perL, param_memory, optimizer_memory, args)
        dynamic_weight = dynamic_weight_list[best_item]
        selected_items.append(best_item)
        total_weight += dynamic_weight
        total_value += values[best_item]
        remaining_items.remove(best_item)

    return selected_items, total_value, total_weight

# Genetic Algorithm (GA) solver
def genetic_knapsack(values, capacity, static_memory_perL, dynamic_memory_perL, param_memory, optimizer_memory, args, population_size=5000, generations=100, mutation_rate=0.1):
    def fitness(individual):
        selected_items = [i for i, sel in enumerate(individual) if sel == 1]
        min_layer = args.lora_layer if not selected_items or min(selected_items) else min(selected_items)
        total_weight = (args.lora_layer - min_layer) * static_memory_perL + len(selected_items) * dynamic_memory_perL + optimizer_memory / args.lora_layer * len(selected_items)
        total_value = sum(values[i] for i, sel in enumerate(individual) if sel == 1)
        if total_weight > capacity:
            return 0  # Invalid solution, penalize heavily
        return total_value

    def crossover(parent1, parent2):
        point = random.randint(1, len(parent1) - 2)
        return parent1[:point] + parent2[point:]

    def mutate(individual):
        return [1 - gene if random.random() < mutation_rate else gene for gene in individual]

    # Initialize population
    population = [[random.randint(0, 1) for _ in range(len(values))] for _ in range(population_size)]
    
    for generation in range(generations):
        population = sorted(population, key=lambda ind: fitness(ind), reverse=True)
        
        # Create new population
        new_population = []
        for _ in range(population_size // 2):
            parent1, parent2 = random.choices(population[:population_size // 2], k=2)
            child1 = crossover(parent1, parent2)
            child2 = crossover(parent2, parent1)
            new_population.append(mutate(child1))
            new_population.append(mutate(child2))
        
        population = new_population

    best_solution = max(population, key=lambda ind: fitness(ind))
    total_value = fitness(best_solution)
    selected_items = [i for i, sel in enumerate(best_solution) if sel == 1]
    total_weight = (args.lora_layer - min(selected_items)) * static_memory_perL + len(selected_items) * dynamic_memory_perL + optimizer_memory / args.lora_layer * len(selected_items)
    return selected_items, total_value, total_weight

# Simulated Annealing (SA) solver
def simulated_annealing_knapsack(values, capacity, static_memory_perL, dynamic_memory_perL, param_memory, optimizer_memory, args, initial_temp=1000, cooling_rate=0.95, iterations=500):
    def fitness(individual):
        total_weight = sum(dynamic_weight_function([j for j, sel in enumerate(individual) if sel == 1], static_memory_perL, dynamic_memory_perL, optimizer_memory, args)[i] 
                           for i, sel in enumerate(individual) if sel == 1)
        total_value = sum(values[i] for i, sel in enumerate(individual) if sel == 1)
        if total_weight > capacity:
            return 0  # Invalid solution
        return total_value

    def neighbor(individual):
        idx = random.randint(0, len(individual) - 1)
        new_individual = individual[:]
        new_individual[idx] = 1 - new_individual[idx]
        return new_individual

    # Initialize with a random solution
    current_solution = [random.randint(0, 1) for _ in range(len(values))]
    current_value = fitness(current_solution)
    best_solution = current_solution
    best_value = current_value

    temperature = initial_temp

    for _ in range(iterations):
        if temperature <= 0:
            break

        new_solution = neighbor(current_solution)
        new_value = fitness(new_solution)

        if new_value > current_value or random.uniform(0, 1) < np.exp((new_value - current_value) / temperature):
            current_solution = new_solution
            current_value = new_value

        if new_value > best_value:
            best_solution = new_solution
            best_value = new_value

        temperature *= cooling_rate

    total_weight = sum(dynamic_weight_function([j for j, sel in enumerate(best_solution) if sel == 1], static_memory_perL, dynamic_memory_perL, optimizer_memory, args)[i] 
                       for i, sel in enumerate(best_solution) if sel == 1)
    
    selected_items = [i for i, sel in enumerate(best_solution) if sel == 1]
    return selected_items, best_value, total_weight

# Test all solvers
def test_solvers(values, capacity, static_memory_perL, dynamic_memory_perL, param_memory, optimizer_memory, args):
    if args.solver == 'greedy':
        # print("Testing Greedy Algorithm:")
        solution, total_value, total_weight = greedy_knapsack(values, capacity, static_memory_perL, dynamic_memory_perL, param_memory, optimizer_memory, args)
        # print(f"Greedy Solution: {sorted(solution)}, Total Value: {total_value}, Total Weight: {total_weight}, Capacity: {capacity}\n")
    elif args.solver == 'genetic':
        print("Testing Genetic Algorithm:")
        solution, total_value, total_weight = genetic_knapsack(values, capacity, static_memory_perL, dynamic_memory_perL, param_memory, optimizer_memory, args)
        print(f"Genetic Algorithm Solution: {solution}, Total Value: {total_value}, Total Weight: {total_weight}, Capacity: {capacity}\n")
    elif args.solver == 'annealing':
        print("Testing Simulated Annealing:")
        solution, total_value, total_weight = simulated_annealing_knapsack(values, capacity, static_memory_perL, dynamic_memory_perL, param_memory, optimizer_memory, args)
        print(f"Simulated Annealing Solution: {solution}, Total Value: {total_value}, Total Weight: {total_weight}, Capacity: {capacity}\n")
    return solution

def knapsack_optimizer(id, args, net_glob, fim_values_unrank, static_memory_perL, dynamic_memory_perL):
    # get value
    values = fim_values_unrank
    # get weights
    size = getattr(args, 'heterogeneous_group'+str(id)+'_lora')
    memory_calculator = get_memory_upper_bound(net_glob, args)
    optimizer_memory = memory_calculator['optimizer_memory']
    # base_weights = dynamic_weight_function(layer_list, static_memory_perL, dynamic_memory_perL, optimizer_memory, args)
    # get capacity
    param_memory = memory_calculator['param_memory']
    capacity = memory_calculator[str(size)+'-layer']
    layer_list = test_solvers(values, capacity, static_memory_perL, dynamic_memory_perL, param_memory, optimizer_memory, args)
    return layer_list

def get_lowest_layer4fim(id, args, net_glob, static_memory_perL, dynamic_memory_perL):
    size = getattr(args, 'heterogeneous_group'+str(id)+'_lora')
    memory_calculator = get_memory_upper_bound(net_glob, args)
    optimizer_memory = memory_calculator['optimizer_memory']
    param_memory = memory_calculator['param_memory']
    capacity = memory_calculator[str(size)+'-layer']
    for l in range(args.lora_layer):
        memory_cost = (args.lora_layer-l) * static_memory_perL + dynamic_memory_perL + param_memory + optimizer_memory / (args.lora_layer-l)
        if memory_cost <= capacity:
            return l


# Min-Max scaling function
def min_max_scaling_(df, epsilon=1e-8):
    mindf = min(df)
    maxdf = max(df)
    return [(x-mindf+epsilon)/(maxdf-mindf+epsilon) for x in df]

# Min-Max scaling function
def min_max_scaling(df, epsilon=1e-8):
    mindf = np.nanmin(df)
    maxdf = np.nanmax(df)
    new_df = []
    for x in df:
        if x is np.nan:
            new_df.append(np.nan)
        else:
            new_df.append((x-mindf+epsilon)/(maxdf-mindf+epsilon))
    return new_df

def cal_fim(local_model, dataset_fim, args, num_batch=None):
    gpu_lock.acquire()
    calc = FIMCalculator(args, local_model, dataset_fim, num_batch=num_batch)
    fim = calc.compute_fim(empirical=True, verbose=True, every_n=None)
    fim_values_unrank = [score[1] for score in fim.items()]
    # scaling_fim_values = min_max_scaling(fim_values_unrank)
    gpu_lock.release()
    return fim_values_unrank

def random_data_sample(data_loader_list, num_data, args):
    dataset = DatasetSplit(data_loader_list.dataset.dataset, set(random.sample(data_loader_list.dataset.idxs, num_data)), args)
    if 'vit' in args.model:
        dataset = DataLoader(dataset, shuffle=True, collate_fn=vit_collate_fn, batch_size=args.batch_size)
    elif 'sst2' in args.dataset or 'qqp' in args.dataset or 'qnli' in args.dataset or 'ledgar' in args.dataset:
        dataset = DataLoader(dataset, shuffle=True, collate_fn=args.data_collator, batch_size=args.batch_size)
    elif 'belebele' in args.dataset:
        dataset = DataLoader(dataset, shuffle=True, collate_fn=DataCollatorForMultipleChoice(tokenizer=args.tokenizer), batch_size=args.batch_size)
    return dataset

# pure local fim
def ffm_fedavg_depthffm_lfim_dropping(args):
    ################################### hyperparameter setup ########################################
    args.logger.info("{:<50}".format("-" * 15 + " data setup " + "-" * 50)[0:60], main_process_only=True)
    args, dataset_train, dataset_test, dataset_val, dataset_public, dict_users, dataset_fim_global = load_partition(args)
    args.logger.info('length of dataset:{}'.format(len(dataset_train) + len(dataset_test)), main_process_only=True)
    args.logger.info('num. of training data:{}'.format(len(dataset_train)), main_process_only=True)
    args.logger.info('num. of testing data:{}'.format(len(dataset_test)), main_process_only=True)
    # print('num. of validation data:{}'.format(len(dataset_val)))
    # print('num. of public data:{}'.format(len(dataset_public)))
    args.logger.info('num. of users:{}'.format(len(dict_users)), main_process_only=True)
    sample_per_users = int(sum([ len(dict_users[i]) for i in range(len(dict_users))])/len(dict_users))
    args.logger.info('average num. of samples per user:{}'.format(sample_per_users), main_process_only=True)

    args.logger.info("{:<50}".format("-" * 15 + " log path " + "-" * 50)[0:60], main_process_only=True)
    if args.accelerator.is_local_main_process:
        writer = SummaryWriter(args.log_path)
    args.logger.info(args.log_path, main_process_only=True)
    
    args.logger.info("{:<50}".format("-" * 15 + " model setup " + "-" * 50)[0:60], main_process_only=True)
    args, net_glob, global_model, args.dim = model_setup(args)
    # memory calculation for ViT
    # print(model_memory_usage_ViT(net_glob))

    args.logger.info('model dim: '+str(args.dim), main_process_only=True)

    ###################################### model initialization ###########################
    t1 = time.time()
    args.logger.info("{:<50}".format("-" * 15 + " training... " + "-" * 50)[0:60], main_process_only=True)
    # initialize data loader for training and/or public dataset
    data_loader_list = []
    for i in range(args.num_users):
        dataset = DatasetSplit(dataset_train, dict_users[i], args)
        if 'vit' in args.model:
            ldr_train = DataLoader(dataset, shuffle=True, collate_fn=vit_collate_fn, batch_size=args.batch_size)
        elif 'sst2' in args.dataset or 'qqp' in args.dataset or 'qnli' in args.dataset or 'ledgar' in args.dataset:
            ldr_train = DataLoader(dataset, shuffle=True, collate_fn=args.data_collator, batch_size=args.batch_size)
        elif 'belebele' in args.dataset:
            ldr_train = DataLoader(dataset, shuffle=True, collate_fn=DataCollatorForMultipleChoice(tokenizer=args.tokenizer), batch_size=args.batch_size)
        data_loader_list.append(ldr_train)
    if dataset_fim_global != None:
        if 'vit' in args.model:
            dataset_fim_global = DataLoader(dataset_fim_global, collate_fn=test_collate_fn, batch_size=args.batch_size)
        elif 'sst2' in args.dataset or 'qqp' in args.dataset or 'qnli' in args.dataset or 'ledgar' in args.dataset:
            dataset_fim_global = DataLoader(dataset_fim_global, shuffle=True, collate_fn=args.data_collator, batch_size=args.batch_size)
        elif 'belebele' in args.dataset:
            dataset_fim_global = DataLoader(dataset_fim_global, shuffle=True, collate_fn=DataCollatorForMultipleChoice(tokenizer=args.tokenizer), batch_size=args.batch_size)

    # heterogenity
    group_num = len(args.heterogeneous_group)
    group_cnt = []
    for g in range(group_num):
        if g == (group_num - 1):
            remind_cnt = args.num_users
            for c in group_cnt:
                remind_cnt -= c
            group_cnt.append(remind_cnt)
        else:    
            group_cnt.append(int(args.num_users * float(Fraction(args.heterogeneous_group[g]))))

    args.user_groupid_list = []
    for id, c in enumerate(group_cnt):
        args.user_groupid_list += [id] * c

    best_test_acc = 0.0
    best_test_f1 = 0.0
    best_test_macro_f1 = 0.0
    best_test_micro_f1 = 0.0
    metric_keys = {'Accuracy': 0, 'F1': 0, 'Macro_F1': 0, "Micro_F1": 0}
    static_memory_perL = get_static_dynamic_activation(net_glob, args)['static']
    dynamic_memory_perL = get_static_dynamic_activation(net_glob, args)['dynamic']
    # hfim
    hist_model_updates = {}
    avg_agg_cnts = [[] for _ in range(args.lora_layer)]
    # lfim
    hist_local_fim_score = [[] for _ in range(args.round)]

    for t in range(args.round):
        args.logger.info('Round: ' + str(t) + '/' + str(args.round), main_process_only=True)
        ## learning rate decaying
        if t+1 % args.lr_step_size == 0: # shakespear: 50, femnist: x, other: 1
            args.local_lr = args.local_lr * args.decay_weight

        ############################################################# FedAvg ##########################################
        ## user selection
        selected_idxs = list(np.random.choice(range(args.num_users), args.num_selected_users, replace=False))
        print('selected client idxs: '+str(selected_idxs))
        ## copy global model
        net_glob.train()
        ## local training
        local_solver = LocalUpdate(args=args)
        local_models, local_losses, local_updates, delta_norms, num_samples = [], [], [], [], []
        
        ###################################################################################
        ################ block ids for each clients - Selection Mechanism ##################
        ###################################################################################
        if t > args.fim_prior_epoch-1 and t % args.fim_every_iter == 0: # bug here -> if fim_every_iter is larger than 1, it will switch between FIM and inverted-tri
            #### Local FIM
            avg_scaling_fim_values = min_max_scaling(np.nanmean(hist_local_fim_score[max(0, t-args.his_local_fim_num):t], axis=(0, 1), keepdims=False).tolist())
            #### Layer Selection for current round
            args.block_ids_list = [[] for _ in range(len(args.user_groupid_list))]
            # for id in args.user_groupid_list:
                # updated_layer_list = knapsack_optimizer(id, args, net_glob, avg_scaling_fim_values, static_memory_perL, dynamic_memory_perL)
                # args.block_ids_list.append(sorted(updated_layer_list))
        else:
            args.block_ids_list = []
            for id in args.user_groupid_list:
                args.block_ids_list.append(getattr(args, 'heterogeneous_group'+str(id)+'_lora_prior'))

        ####################################################################################
        # hfim
        local_agg_cnts = [0] * args.lora_layer
        # local training
        for num_index, i in enumerate(selected_idxs):
            if args.peft == 'lora':
                # combine agg-local fim and local fim
                if 'avg_scaling_fim_values' in locals() or 'avg_scaling_fim_values' in globals():
                    # calculate pre local fim
                    # local_fim_score_before = cal_fim(copy.deepcopy(net_glob), random_data_sample(data_loader_list[i], 50, args), args=args) # some client may not be able to calculate the fim score
                    local_fim_score_before = cal_fim(copy.deepcopy(net_glob), data_loader_list[i], args=args, num_batch=7) # some client may not be able to calculate the fim score
                    lowest_layer4fim = get_lowest_layer4fim(args.user_groupid_list[i], args, net_glob, static_memory_perL, dynamic_memory_perL)
                    local_fim_score_before = [
                        score if idx >= lowest_layer4fim else np.nan 
                        for idx, score in enumerate(local_fim_score_before)
                    ]
                    local_fim_score_before = min_max_scaling(local_fim_score_before)
                    avg_combined_fim_values = min_max_scaling([x+y for x, y in zip(local_fim_score_before, avg_scaling_fim_values)])
                    avg_combined_fim_values = min_max_scaling(np.nanmean(np.array([local_fim_score_before, avg_scaling_fim_values]), axis=0).tolist())
                    dic_fim = {str(i):x for i,x in enumerate(avg_combined_fim_values)}
                    sorted_items = sorted(dic_fim.items(), key=lambda x: x[1], reverse=True)
                    keys = [int(re.findall(r'\d+', item[0])[0]) for item in sorted_items]
                    # get information
                    size = getattr(args, 'heterogeneous_group'+str(args.user_groupid_list[i])+'_lora')
                    memory_calculator = get_memory_upper_bound(net_glob, args)
                    max_activation_memory = memory_calculator[str(size)+'-layer']
                    param_memory = memory_calculator['param_memory']
                    optimizer_memory = memory_calculator['optimizer_memory'] / args.lora_layer * size
                    layer_list = keys[:size]
                    activation_memory_cost = (args.lora_layer - min(layer_list)) * static_memory_perL + len(layer_list) * dynamic_memory_perL + param_memory + optimizer_memory
                    updated_layer_list = layer_list
                    while activation_memory_cost > max_activation_memory and len(updated_layer_list)>1:
                        updated_layer_list = [x for x in updated_layer_list if x != min(updated_layer_list)]
                        static_layer = args.lora_layer - min(updated_layer_list)
                        optimizer_memory = optimizer_memory / (len(updated_layer_list)+1) * len(updated_layer_list)
                        activation_memory_cost = static_layer * static_memory_perL + dynamic_memory_perL * len(updated_layer_list) + param_memory + optimizer_memory
                    args.block_ids_list[i] = updated_layer_list
                # local training
                local_model, local_loss, no_weight_lora =  local_solver.lora_tuning(model=copy.deepcopy(net_glob),
                                                                                    ldr_train=data_loader_list[i],
                                                                                    args=args,
                                                                                    client_index=num_index,
                                                                                    client_real_id=i,
                                                                                    round=t,
                                                                                    hete_group_id=args.user_groupid_list[i])
                local_model4fim = copy.deepcopy(net_glob)
                local_model4fim.load_state_dict(local_model)
                # local_fim_score = cal_fim(local_model4fim, random_data_sample(data_loader_list[i], 50, args), args=args)
                local_fim_score = cal_fim(local_model4fim, data_loader_list[i], args=args, num_batch=7)
                local_fim_score = [
                    score if idx in args.block_ids_list[i] else np.nan 
                    for idx, score in enumerate(local_fim_score)
                ]
                local_fim_score = min_max_scaling(local_fim_score)
                hist_local_fim_score[t].append(local_fim_score)
                if args.accelerator.is_local_main_process:
                    writer.add_histogram('fim'+str(num_index), np.array([x for x in local_fim_score if not np.isnan(x)]), t)
            if local_loss:
                local_losses.append(local_loss)
            # compute model update
            model_update = {}
            if args.peft == 'lora':
                for k in global_model.keys():
                    if 'lora' in k: # no classifier
                        if int(re.findall(r"\d+", k)[0]) not in no_weight_lora:
                            model_update[k] = local_model[k].detach().cpu() - global_model[k].detach().cpu() 
            else:
                model_update = {k: local_model[k].detach().cpu() - global_model[k].detach().cpu() for k in global_model.keys()}
            # compute model update norm
            norm_updates = []
            for k in model_update.keys():
                norm_updates.append(torch.flatten(model_update[k]))
            if len(norm_updates) > 0:
                delta_norm = torch.norm(torch.cat(norm_updates))
            else:
                delta_norm = None
            # delta_norm = torch.norm(torch.cat([torch.flatten(model_update[k])for k in model_update.keys()]))
            if delta_norm:
                delta_norms.append(delta_norm)

            local_updates.append(model_update)
            num_samples.append(len(data_loader_list[i]))
            for gi in args.block_ids_list[i]:
                local_agg_cnts[gi] += 1

        if len(local_updates) == 0:
            args.logger.info('The number of trainable client is 0, skip the round for average')
            continue
        # metrics
        # train_loss.append(sum(local_losses) / args.num_selected_users)
        # median_model_norm.append(torch.median(torch.stack(delta_norms)).cpu())
        if len(delta_norms) > 0:
            norm = torch.median(torch.stack(delta_norms)).cpu()
        else:
            norm = 100
        if len(local_losses) > 0:
            train_loss = sum(local_losses) / len(local_losses)
        else:
            train_loss = 100
        if args.accelerator.is_local_main_process:
            writer.add_scalar('norm', norm, t)
            writer.add_scalar('train_loss', train_loss, t)

        global_model_ = copy.deepcopy(global_model)
        if hasattr(args, 'aggregation'):
            if args.aggregation ==  'weighted_average':
                global_model = weighted_average_lora_depthfl(args, global_model, local_updates, num_samples)
            elif args.aggregation == 'dynamic_history_average':
                global_model = dynamic_history_average_lora_depthfl(args, global_model, local_updates, hist_model_updates, local_agg_cnts, avg_agg_cnts)
        else:
            global_model = average_lora_depthfl(args, global_model, local_updates)

        for index, _ in enumerate(avg_agg_cnts):
            avg_agg_cnts[index] = avg_agg_cnts[index] + [local_agg_cnts[index]]
            if len(avg_agg_cnts[index]) > 10: # control the history
                avg_agg_cnts[index].pop(0)
        for k in global_model_.keys():
            hist_model_updates[k] = global_model[k].detach().cpu() -  global_model_[k].detach().cpu()

        # test global model on server side
        net_glob.load_state_dict(global_model)
        net_glob.eval()
        if 'vit' in args.model:
            test_acc, test_loss = test_vit(copy.deepcopy(net_glob), dataset_test, args, t)
            # metrics
            if args.accelerator.is_local_main_process:
                writer.add_scalar('test_acc', test_acc, t)
                if test_acc > best_test_acc:
                    best_test_acc = test_acc
                    metric_keys['Accuracy'] = 1
            args.logger.info('t {:3d}: train_loss = {:.3f}, norm = {:.3f}, test_acc = {:.3f}'.
                format(t, train_loss, norm, test_acc), main_process_only=True)
        elif 'bert' in args.model:
            if 'sst2' in args.dataset:
                test_acc, test_loss = test_sst2(copy.deepcopy(net_glob), dataset_test, args, t)
                # metrics
                if args.accelerator.is_local_main_process:
                    writer.add_scalar('test_acc', test_acc, t)
                    if test_acc > best_test_acc:
                        best_test_acc = test_acc
                        metric_keys['Accuracy'] = 1
                args.logger.info('t {:3d}: train_loss = {:.3f}, norm = {:.3f}, test_acc = {:.3f}'.
                    format(t, train_loss, norm, test_acc), main_process_only=True)
            elif 'qqp' in args.dataset:
                test_f1, test_acc, test_loss = test_qqp(copy.deepcopy(net_glob), dataset_test, args, t)
                # metrics
                if args.accelerator.is_local_main_process:
                    writer.add_scalar('test_acc', test_acc, t)
                    writer.add_scalar('test_f1', test_f1, t)

                    if test_f1 > best_test_f1:
                        best_test_f1 = test_f1
                        # best performance based on f1
                        best_test_acc = test_acc
                        metric_keys['Accuracy'] = 1
                        metric_keys['F1'] = 1
                args.logger.info('t {:3d}: train_loss = {:.3f}, norm = {:.3f}, test_f1 = {:.3f}, test_acc = {:.3f}'.
                    format(t, train_loss, norm, test_f1, test_acc), main_process_only=True)
            elif 'qnli' in args.dataset:
                test_acc, test_loss = test_qnli(copy.deepcopy(net_glob), dataset_test, args, t)
                # metrics
                if args.accelerator.is_local_main_process:
                    writer.add_scalar('test_acc', test_acc, t)
                    if test_acc > best_test_acc:
                        best_test_acc = test_acc
                        metric_keys['Accuracy'] = 1
                args.logger.info('t {:3d}: train_loss = {:.3f}, norm = {:.3f}, test_acc = {:.3f}'.
                    format(t, train_loss, norm, test_acc), main_process_only=True)
            elif 'ledgar' in args.dataset:
                test_macro_f1, test_micro_f1, test_loss = test_ledgar(copy.deepcopy(net_glob), dataset_test, args, t)
                # metrics
                if args.accelerator.is_local_main_process:
                    writer.add_scalar('test_macro_f1', test_macro_f1, t)
                    writer.add_scalar('test_micro_f1', test_micro_f1, t)
                    if test_micro_f1 > best_test_micro_f1:
                        best_test_micro_f1 = test_micro_f1
                        best_test_macro_f1 = test_macro_f1
                        metric_keys['Macro_F1'] = 1
                        metric_keys['Micro_F1'] = 1

                args.logger.info('t {:3d}: train_loss = {:.3f}, norm = {:.3f}, test_macro_f1 = {:.3f}, test_micro_f1 = {:.3f}'.
                    format(t, train_loss, norm, test_macro_f1, test_micro_f1), main_process_only=True)
            elif 'belebele' in args.dataset:
                test_acc, test_loss = test_belebele(copy.deepcopy(net_glob), dataset_test, args, t)
                # metrics
                if args.accelerator.is_local_main_process:
                    writer.add_scalar('test_acc', test_acc, t)
                    if test_acc > best_test_acc:
                        best_test_acc = test_acc
                        metric_keys['Accuracy'] = 1
                args.logger.info('t {:3d}: train_loss = {:.3f}, norm = {:.3f}, test_acc = {:.3f}'.
                    format(t, train_loss, norm, test_acc), main_process_only=True)
        else:
            test_acc, test_loss = test(copy.deepcopy(net_glob), dataset_test, args)
            # metrics
            if args.accelerator.is_local_main_process:
                writer.add_scalar('test_acc', test_acc, t)
                if test_acc > best_test_acc:
                    best_test_acc = test_acc
                    metric_keys['Accuracy'] = 1
            args.logger.info('t {:3d}: train_loss = {:.3f}, norm = {:.3f}, test_acc = {:.3f}'.
                format(t, train_loss, norm, test_acc), main_process_only=True)

        args.accelerator.wait_for_everyone()

    return (best_test_acc, best_test_f1, best_test_macro_f1, best_test_micro_f1), metric_keys