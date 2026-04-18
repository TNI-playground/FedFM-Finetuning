import torch
import random
import numpy as np
import copy
from utils.model_utils import model_clip
from collections import defaultdict
import re
from tqdm import tqdm

def average(args, global_model, local_updates):
    '''
    simple average
    '''
    model_update = {k: local_updates[0][k] *0.0 for k in local_updates[0].keys()}
    for i in range(len(local_updates)):
        model_update = {k: model_update[k] +  local_updates[i][k] for k in global_model.keys()}

    global_model = {k: global_model[k] +  model_update[k]/ len(local_updates) for k in global_model.keys()}

    return global_model

def average_lora(args, global_model, local_updates):
    '''
    simple average
    '''
    model_update = {k: local_updates[0][k] *0.0 for k in local_updates[0].keys()}
    for i in range(len(local_updates)):
        if args.peft == 'lora':
            model_update = {k: model_update[k] +  local_updates[i][k] for k in global_model.keys() if 'lora' in k}
        else:
            model_update = {k: model_update[k] +  local_updates[i][k] for k in global_model.keys()}
    if args.peft == 'lora':
        for k in global_model.keys():
            if 'lora' in k:
                global_model[k] = global_model[k].detach().cpu() +  model_update[k]/ len(local_updates)
    else:
        global_model = {k: global_model[k].detach().cpu() +  model_update[k]/ len(local_updates) for k in global_model.keys()}

    return global_model

def average_lora_depthfl(args, global_model, loc_updates):
    '''
    hetero average
    '''
    model_update_avg_dict = {}

    for k in global_model.keys():
        if args.model == 'nvidia/mit-b0':
            if 'attention.self.query.bias' in k or 'attention.self.value.bias' in k or 'lora' in k or 'decode_head.modules_to_save.default.linear_' in k or 'decode_head.modules_to_save.default.batch_norm.weight' in k or 'decode_head.modules_to_save.default.batch_norm.bias' in k or 'decode_head.modules_to_save.default.classifier' in k:
                for loc_update in loc_updates:
                    if k in loc_update:
                        if k in model_update_avg_dict:
                            model_update_avg_dict[k].append(loc_update[k])
                        else:
                            model_update_avg_dict[k] = []
                            model_update_avg_dict[k].append(loc_update[k])
        else:
            if 'lora' in k or 'classifier' in k:
                for loc_update in loc_updates:
                    if k in loc_update:
                        if k in model_update_avg_dict:
                            model_update_avg_dict[k].append(loc_update[k])
                        else:
                            model_update_avg_dict[k] = []
                            model_update_avg_dict[k].append(loc_update[k])

    for k in global_model.keys():
        if k in model_update_avg_dict:
            global_model[k] = global_model[k].detach().cpu() +  sum(model_update_avg_dict[k]) / len(model_update_avg_dict[k])

    return global_model

def weighted_average_lora_depthfl(args, global_model, loc_updates, num_samples):
    '''
    weighted hetero average
    '''
    model_update_avg_dict = {}
    model_weights_cnt = {}
    model_weights_list = {}

    for k in global_model.keys():
        if 'lora' in k or 'classifier' in k: # classifier is not included
            for client_i, loc_update in enumerate(loc_updates):
                if k in loc_update:
                    if k in model_update_avg_dict:
                        model_update_avg_dict[k].append(loc_update[k])
                        model_weights_cnt[k] += num_samples[client_i]
                        model_weights_list[k].append(num_samples[client_i])
                    else:
                        model_update_avg_dict[k] = []
                        model_update_avg_dict[k].append(loc_update[k])
                        model_weights_cnt[k] = 0.0
                        model_weights_cnt[k] += num_samples[client_i]
                        model_weights_list[k] = []
                        model_weights_list[k].append(num_samples[client_i])

    for k in global_model.keys():
        if k in model_update_avg_dict:
            weight_based = model_weights_cnt[k]
            model_weights_list[k] = [item/weight_based for item in model_weights_list[k]]
            global_model[k] = global_model[k].detach().cpu() + sum([model*weight for model, weight in zip(model_update_avg_dict[k], model_weights_list[k])])

    return global_model

def dynamic_history_average_lora_depthfl(args, global_model, loc_updates, his_updates, local_agg_cnts, avg_agg_cnts):
    '''
    hetero average
    '''
    model_update_avg_dict = {}
    model_update_avg_dict_ = {}

    for k in global_model.keys():
        if 'lora' in k or 'classifier' in k or 'decode_head' in k:
            for loc_update in loc_updates:
                if k in loc_update:
                    if k in model_update_avg_dict:
                        model_update_avg_dict[k].append(loc_update[k])
                    else:
                        model_update_avg_dict[k] = []
                        model_update_avg_dict[k].append(loc_update[k])

    # for k in global_model.keys():
    #     if k in model_update_avg_dict:
    #         global_model[k] = global_model[k].detach().cpu() +  sum(model_update_avg_dict[k]) / len(model_update_avg_dict[k])

    for k in model_update_avg_dict.keys():
            model_update_avg_dict_[k] = sum(model_update_avg_dict[k]) / len(model_update_avg_dict[k])

    def unmap_strs(strs):
        result = []
        for s in strs:
            x, y = s.split(".")
            n = int(x) * 2 + int(y)
            result.append(n)
        return result

    # dynamic history aggregation
    if len(his_updates) != 0:
        for k in model_update_avg_dict.keys():
            if 'lora' in k:
                if 'nvidia/mit-b0' in args.model:
                    layer_num = re.findall(r"\d+\.\d+", k)[0]
                    layer_num = int(unmap_strs([layer_num])[0])
                else:
                    layer_num = int(re.findall(r'\d+', k)[0])
                n_t = local_agg_cnts[layer_num]
                n_ref = np.mean(np.array(avg_agg_cnts[layer_num]))
                print('current_model/hist_model: '+str(n_t/(n_t+n_ref))+'/'+str(n_ref/(n_t+n_ref)))
                global_model[k] = global_model[k].detach().cpu() + n_t/(n_t+n_ref)*model_update_avg_dict_[k].detach().cpu() + n_ref/(n_t+n_ref)*his_updates[k]
            else:
                global_model[k] = global_model[k].detach().cpu() + model_update_avg_dict_[k].detach().cpu()
    return global_model

def dynamic_history_average_lora_depthfl_stagg(args, global_model, loc_updates, his_updates, local_agg_cnts, avg_agg_cnts):
    '''
    hetero average
    '''
    model_update_avg_dict = {}
    model_update_avg_dict_ = {}

    for k in global_model.keys():
        if 'lora' in k or 'classifier' in k:
            for loc_update in loc_updates:
                if k in loc_update:
                    if k in model_update_avg_dict:
                        model_update_avg_dict[k].append(loc_update[k])
                    else:
                        model_update_avg_dict[k] = []
                        model_update_avg_dict[k].append(loc_update[k])

    # for k in global_model.keys():
    #     if k in model_update_avg_dict:
    #         global_model[k] = global_model[k].detach().cpu() +  sum(model_update_avg_dict[k]) / len(model_update_avg_dict[k])

    for k in model_update_avg_dict.keys():
            model_update_avg_dict_[k] = sum(model_update_avg_dict[k]) / len(model_update_avg_dict[k])

    # dynamic history aggregation
    if len(his_updates) != 0:
        for k in model_update_avg_dict.keys():
            layer_num = int(re.findall(r'\d+', k)[0])
            n_t = local_agg_cnts[layer_num]
            n_ref = np.mean(np.array(avg_agg_cnts[layer_num]))
            global_model[k] = global_model[k].detach().cpu() + (1/2)*model_update_avg_dict_[k].detach().cpu() + (1/2)*his_updates[k]

    return global_model

def average_lora_hetfl(args, global_model, loc_updates):
    '''
    hetero average
    '''
    update_weights = []
    for updates in loc_updates:
        svd_weights = []
        keys = list(updates.keys())
        for i in range(0, len(keys), 2):
            keyA = keys[i]
            keyB = keys[i+1]
            tensorA = updates[keyA]
            tensorB = updates[keyB]
            tensorSVD = torch.matmul(tensorB, tensorA)
            svd_weights.append(tensorSVD)
        svd_weights = torch.stack(svd_weights)
        frobenius_norm = np.linalg.norm(tensorSVD, 'fro')
        update_weights.append(frobenius_norm)
    update_weights = update_weights / np.sum(update_weights)
    args.logger.info(update_weights, main_process_only=True)
    for index, (u, w) in enumerate(zip(loc_updates, update_weights)):
        loc_updates[index] = {key: value * w for key, value in u.items()}

    model_update_avg_dict = {}
    for k in global_model.keys():
        if 'lora' in k or 'classifier' in k:
            for loc_update in loc_updates:
                if k in loc_update:
                    if k in model_update_avg_dict:
                        model_update_avg_dict[k].append(loc_update[k])
                    else:
                        model_update_avg_dict[k] = []
                        model_update_avg_dict[k].append(loc_update[k])

    for k in global_model.keys():
        if k in model_update_avg_dict:
            if 'lora_A' in k:
                for i in range(global_model[k].size(0)):
                    temp = []
                    for tensor in model_update_avg_dict[k]:
                        if i < tensor.size(0):
                            temp.append(tensor[i, :])
                    if temp:
                        # global_model[k][i, :] = global_model[k][i, :].detach().cpu() + torch.stack(temp).mean(dim=0)
                        global_model[k][i, :] = global_model[k][i, :].detach().cpu() + torch.stack(temp).sum(dim=0)
            elif 'lora_B' in k:
                for i in range(global_model[k].size(1)):
                    temp = []
                    for tensor in model_update_avg_dict[k]:
                        if i < tensor.size(1):
                            temp.append(tensor[:, i])
                    if temp:
                        # global_model[k][:, i] = global_model[k][:, i].detach().cpu() + torch.stack(temp).mean(dim=0)
                        global_model[k][:, i] = global_model[k][:, i].detach().cpu() + torch.stack(temp).sum(dim=0)
    return global_model

def average_lora_hetfl_dropping(args, global_model, loc_updates):
    '''
    hetero average
    '''
    # update_weights = []
    # for updates in loc_updates:
    #     svd_weights = []
    #     keys = list(updates.keys())
    #     for i in range(0, len(keys), 2):
    #         keyA = keys[i]
    #         keyB = keys[i+1]
    #         tensorA = updates[keyA]
    #         tensorB = updates[keyB]
    #         tensorSVD = torch.matmul(tensorB, tensorA)
    #         svd_weights.append(tensorSVD)
    #     svd_weights = torch.stack(svd_weights)
    #     frobenius_norm = np.linalg.norm(tensorSVD, 'fro')
    #     update_weights.append(frobenius_norm)
    # update_weights = update_weights / np.sum(update_weights)
    # args.logger.info(update_weights, main_process_only=True)
    # for index, (u, w) in enumerate(zip(loc_updates, update_weights)):
    #     loc_updates[index] = {key: value * w for key, value in u.items()}

    model_update_avg_dict = {}
    for k in global_model.keys():
        if 'lora' in k or 'classifier' in k or 'decode_head' in k:
            for loc_update in loc_updates:
                if k in loc_update:
                    if k in model_update_avg_dict:
                        model_update_avg_dict[k].append(loc_update[k])
                    else:
                        model_update_avg_dict[k] = []
                        model_update_avg_dict[k].append(loc_update[k])

    for k in global_model.keys():
        if k in model_update_avg_dict:
            if 'lora_A' in k:
                for i in range(global_model[k].size(0)):
                    temp = []
                    for tensor in model_update_avg_dict[k]:
                        if i < tensor.size(0):
                            temp.append(tensor[i, :])
                    if temp:
                        # global_model[k][i, :] = global_model[k][i, :].detach().cpu() + torch.stack(temp).mean(dim=0)
                        global_model[k][i, :] = global_model[k][i, :].detach().cpu() + torch.stack(temp).sum(dim=0)
            elif 'lora_B' in k:
                for i in range(global_model[k].size(1)):
                    temp = []
                    for tensor in model_update_avg_dict[k]:
                        if i < tensor.size(1):
                            temp.append(tensor[:, i])
                    if temp:
                        # global_model[k][:, i] = global_model[k][:, i].detach().cpu() + torch.stack(temp).mean(dim=0)
                        global_model[k][:, i] = global_model[k][:, i].detach().cpu() + torch.stack(temp).sum(dim=0)
            else:
                global_model[k] = global_model[k].detach().cpu() + sum(model_update_avg_dict[k]) / len(model_update_avg_dict[k])
    return global_model

def average_lora_flora_dropping(args, global_model, loc_updates, model_raw_weights):
    '''
    flora average
    '''
    model_update_avg_dict = {}
    for k in global_model.keys():
        if 'lora' in k or 'classifier' in k or 'decode_head' in k:
            for loc_update in loc_updates:
                if k in loc_update:
                    if k in model_update_avg_dict:
                        model_update_avg_dict[k].append(loc_update[k])
                    else:
                        model_update_avg_dict[k] = []
                        model_update_avg_dict[k].append(loc_update[k])

    lora_layer = args.lora_layer
    model_update_groups = defaultdict(dict)
    for k, v in model_update_avg_dict.items():
        if 'lora' in k:
            prefix = k.split('lora_')[0]+"weight" # ex. ['base_model.model.model.decoder.layers.0.self_attn.v_proj.', 'A.default.weight']
            lora_prefix = k.split('lora_')[1][0]
            if lora_prefix == 'A':
                model_update_groups[prefix][lora_prefix] = torch.cat(v, dim=0)
            elif lora_prefix == 'B':
                model_update_groups[prefix][lora_prefix] = torch.cat(v, dim=1)
            else:
                raise Exception('Something wrong')
        else:
            model_update_groups[k] = torch.stack(v, dim=0).mean(dim=0)

    for k in global_model.keys():
        if 'decode_head' not in k:
            if k in model_update_groups:
                A_weights = model_update_groups[k]['A']
                B_weights = model_update_groups[k]['B']
                tensorSVD = torch.matmul(B_weights, A_weights)
                global_model[k] = global_model[k].detach().cpu() + tensorSVD
                model_raw_weights[k.replace('base_model.model.', '')] = global_model[k]
        else:
            if k in model_update_groups:
                if 'modules_to_save' not in k:
                    global_model[k] = global_model[k].detach().cpu() + model_update_groups[k]
                    model_raw_weights[k.replace('base_model.model.', '')] = global_model[k]

    return global_model, model_raw_weights

def average_lora_flexlora_dropping(args, global_model, loc_updates):
    '''
    flexlora average
    '''
    def distribute_weight_fast(svd_weights, max_rank):
        u, s, v = torch.svd(svd_weights)
        U = u[:, :max_rank]
        S = s[:max_rank]
        V = v.T[:max_rank, :]
        lora_B = U @ torch.diag(S)
        lora_A = V
        # merge_rate = 2
        merge_rate = max_rank/max_rank
        return lora_A, (lora_B / merge_rate), u, s, v

    model_update_avg_dict = {}
    for k in global_model.keys():
        if 'lora' in k or 'classifier' in k or 'decode_head' in k:
            for loc_update in loc_updates:
                if k in loc_update:
                    if k in model_update_avg_dict:
                        model_update_avg_dict[k].append(loc_update[k])
                    else:
                        model_update_avg_dict[k] = []
                        model_update_avg_dict[k].append(loc_update[k])

    lora_layer = args.lora_layer
    model_update_groups = defaultdict(dict)
    for k, v in model_update_avg_dict.items():
        if 'lora' in k:
            prefix = k.split('lora_')[0]+"weight" # ex. ['base_model.model.model.decoder.layers.0.self_attn.v_proj.', 'A.default.weight']
            lora_prefix = k.split('lora_')[1][0]
            
            if lora_prefix == 'A':
                model_update_groups[prefix][lora_prefix] = v
            elif lora_prefix == 'B':
                model_update_groups[prefix][lora_prefix] = v
            else:
                raise Exception('Something wrong')
        else:
            model_update_groups[k] = torch.stack(v, dim=0).mean(dim=0)

    shadow_global_model = defaultdict(dict)
    for k in tqdm(global_model.keys()):
        if k in model_update_groups:
            if args.model == 'nvidia/mit-b0':
                if 'segformer' in k:
                    A_weights = model_update_groups[k]['A']
                    B_weights = model_update_groups[k]['B']
                    tensorSVD_list = []
                    for A, B in zip(A_weights, B_weights):
                        merge_rate = getattr(args, 'heterogeneous_group'+str(len(args.heterogeneous_group)-1)+'_lora_rank') / B.shape[1]
                        tensorSVD = torch.matmul(B, A) * merge_rate
                        tensorSVD_list.append(tensorSVD)
                    avg_tensorSVD = torch.mean(torch.stack(tensorSVD_list), dim=0)
                    shadow_global_model[k] = avg_tensorSVD
                    new_A, new_B, u, s, v = distribute_weight_fast(avg_tensorSVD, getattr(args, 'heterogeneous_group'+str(len(args.heterogeneous_group)-1)+'_lora_rank'))
                    global_model[k.replace('weight', 'lora_A.default.weight')] = new_A
                    global_model[k.replace('weight', 'lora_B.default.weight')] = new_B
                    shadow_global_model[k+'.u'] = u
                    shadow_global_model[k+'.s'] = s
                    shadow_global_model[k+'.v'] = v
                elif 'decode_head' in k:
                    global_model[k] = global_model[k].detach().cpu() + model_update_groups[k]
            else:
                A_weights = model_update_groups[k]['A']
                B_weights = model_update_groups[k]['B']
                tensorSVD_list = []
                for A, B in zip(A_weights, B_weights):
                    merge_rate = getattr(args, 'heterogeneous_group'+str(len(args.heterogeneous_group)-1)+'_lora_rank') / B.shape[1]
                    tensorSVD = torch.matmul(B, A) * merge_rate
                    tensorSVD_list.append(tensorSVD)
                avg_tensorSVD = torch.mean(torch.stack(tensorSVD_list), dim=0)
                shadow_global_model[k] = avg_tensorSVD
                new_A, new_B, u, s, v = distribute_weight_fast(avg_tensorSVD, getattr(args, 'heterogeneous_group'+str(len(args.heterogeneous_group)-1)+'_lora_rank'))
                global_model[k.replace('weight', 'lora_A.default.weight')] = new_A
                global_model[k.replace('weight', 'lora_B.default.weight')] = new_B
                shadow_global_model[k+'.u'] = u
                shadow_global_model[k+'.s'] = s
                shadow_global_model[k+'.v'] = v

    return global_model, shadow_global_model
