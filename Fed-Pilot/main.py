import torch, random, argparse, os
from algorithms.engine.ffm_fedavg_depthfl import ffm_fedavg_depthfl
from algorithms.engine.ffm_fedavg_fedra_dropping import ffm_fedavg_fedra_dropping
from algorithms.engine.ffm_fedavg_hetlora_dropping import ffm_fedavg_hetlora_dropping
from algorithms.engine.ffm_fedavg_flora_dropping import ffm_fedavg_flora_dropping
from algorithms.engine.ffm_fedavg_flexlora_dropping import ffm_fedavg_flexlora_dropping
from algorithms.engine.ffm_fedavg_depthffm_lhfim_knapsack import ffm_fedavg_depthffm_lhfim_knapsack
from algorithms.engine.ffm_fedavg_depthffm_lhfim_knapsack_layerindicator import ffm_fedavg_depthffm_lhfim_knapsack_layerindicator
from algorithms.engine.ffm_fedavg_depthffm_lhfim_knapsack_dig_5 import ffm_fedavg_depthffm_lhfim_knapsack_dig_5
from algorithms.engine.ffm_fedavg_depthffm_lhfim_knapsack_dig_10 import ffm_fedavg_depthffm_lhfim_knapsack_dig_10
# Tool - communication cost
from algorithms.engine.ffm_fedavg_depthffm_lhfim_knapsack_comm_cost import ffm_fedavg_depthffm_lhfim_knapsack_comm_cost
from algorithms.engine.ffm_fedavg_fedra_dropping_comm_cost import ffm_fedavg_fedra_dropping_comm_cost
from algorithms.engine.ffm_fedavg_flora_dropping_comm_cost import ffm_fedavg_flora_dropping_comm_cost
from algorithms.engine.ffm_fedavg_flexlora_dropping_comm_cost import ffm_fedavg_flexlora_dropping_comm_cost
from algorithms.engine.ffm_fedavg_hetlora_dropping_comm_cost import ffm_fedavg_hetlora_dropping_comm_cost
# Tool - memory
from algorithms.engine.ffm_fedavg_depthffm_lhfim_knapsack_memory_cost import ffm_fedavg_depthffm_lhfim_knapsack_memory_cost
from algorithms.engine.ffm_fedavg_fedra_dropping_memory_cost import ffm_fedavg_fedra_dropping_memory_cost
# Ablation
from algorithms.engine.ablation.ffm_fedavg_depthffm_fim_knapsack import ffm_fedavg_depthffm_fim_knapsack
from algorithms.engine.ablation.ffm_fedavg_depthffm_hfim_knapsack import ffm_fedavg_depthffm_hfim_knapsack
from algorithms.engine.ablation.ffm_fedavg_depthffm_lfim_knapsack import ffm_fedavg_depthffm_lfim_knapsack
from algorithms.engine.ablation.ffm_fedavg_depthffm_lfim_dropping import ffm_fedavg_depthffm_lfim_dropping
from algorithms.engine.ablation.ffm_fedavg_depthffm_lhfim_knapsack_plocal import ffm_fedavg_depthffm_lhfim_knapsack_plocal
from algorithms.engine.ablation.ffm_fedavg_depthffm_lhfim_knapsack_STAgg import ffm_fedavg_depthffm_lhfim_knapsack_STAgg
from algorithms.engine.ablation.ffm_fedavg_depthffm_fim_dropping import ffm_fedavg_depthffm_fim_dropping
from algorithms.engine.ablation.ffm_fedavg_depthffm_fim_indicator import ffm_fedavg_depthffm_fim_indicator
from algorithms.engine.ffm_fedavg_fedra import ffm_fedavg_fedra
from algorithms.engine.ffm_fedavg_hetlora import ffm_fedavg_hetlora
# from algorithms.engine.ffm_fedavg_flora import ffm_fedavg_flora

from accelerate import Accelerator
from accelerate import DistributedDataParallelKwargs
from accelerate.logging import get_logger
from utils.log_utils import set_log_path

from mmengine.config import Config
import logging
from datetime import datetime
import sys
import numpy as np
import copy


os.environ['NCCL_P2P_DISABLE']='1'
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

def merge_config(config, args):
    for arg in vars(args):
        setattr(config, arg, getattr(args, arg))
    return config

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu',
                        type=list,
                        default=0,
                        help="GPU ID, -1 for CPU")
    parser.add_argument('--seed',
                        type=int,
                        default=1,
                        help="seed")
    parser.add_argument('--repeat', type=int, default=1, help='repeat index')
    parser.add_argument('--vis_label_diversity', type=int, default=0, help='vis_label_diversity')
    parser.add_argument('--freeze_datasplit', type=int, default=0, help='freeze to save dict_users.pik or not')
    # Modify following configure to test with different settings
    parser.add_argument('--config_name', type=str,
                        # default='experiments/cifar100_vit_lora-4l/depthffm_fim_indicator-4321_10/image_cifar100_vit_fedavg_depthffm_fim_indicator-3_6_9_12-bone-4321_10_iid-noprior-s0-e1.yaml',
                        # default='experiments/cifar100_vit_lora-4l/6_8_10_12-intri-4321_10/image_cifar100_vit_fedavg_depthfl-6_8_10_12-intri-4321_10_iid.yaml',
                        # default='experiments/cifar100_vit_lora-4l/depthffm_fim_indicator-4321_10/image_cifar100_vit_fedavg_depthffm_fim_indicator-3_6_9_12-bone-4321_10_noniid-pat_20_dir-noprior-s0-e1.yaml',
                        # default='experiments/cifar100_vit_lora-4l/depthffm_fim_dropping-4321_10/image_cifar100_vit_fedavg_depthffm_fim_dropping-6_8_10_12-bone-4321_10_iid-noprior-s0-e1.yaml',
                        # default='experiments/cifar100_vit_lora-4l/fedra_dropping-4321_10/image_cifar100_vit_fedavg_fedra_dropping-3_6_9_12-rnd-4321_10_iid.yaml',
                        # default='experiments/cifar100_vit_lora-4l/depthffm_fim_knapsack-4321_10/image_cifar100_vit_fedavg_depthffm_fim_knapsack-3_6_9_12-bone-4321_10_iid-noprior-s0-e1.yaml',
                        # default='experiments/cifar100_vit_lora-4l/depthffm_hfim_knapsack-4321_10/image_cifar100_vit_fedavg_depthffm_hfim_knapsack-3_6_9_12-bone-4321_10_iid-noprior-s0-e1.yaml',
                        # default='experiments/cifar100_vit_lora-4l/depthffm_lfim_knapsack-4321_10/image_cifar100_vit_fedavg_depthffm_lfim_knapsack-3_6_9_12-bone-4321_10_iid-noprior-s0-e1.yaml',
                        # default='experiments/cifar100_vit_lora-4l/depthffm_lhfim_knapsack-4321_10/image_cifar100_vit_fedavg_depthffm_lhfim_knapsack-3_6_9_12-bone-4321_10_iid-noprior-s0-e1.yaml',
                        # default='experiments/cifar100_vit_lora-4l/depthffm_lfim_dropping-4321_10/image_cifar100_vit_fedavg_depthffm_lfim_dropping-3_6_9_12-bone-4321_10_iid-noprior-s0-e1.yaml',
                        # default='experiments/cifar100_vit_lora-4l/fedra-4321_10/image_cifar100_vit_fedavg_fedra-3_6_9_12-rnd-4321_10_iid.yaml',
                        # default='experiments/cifar100_vit_lora-4l/depthffm_lhfim_knapsack-STAgg-4321_10/image_cifar100_vit_fedavg_depthffm_lhfim_knapsack-STAgg-3_6_9_12-bone-4321_10_iid-noprior-s0-e1.yaml',
                        # default='experiments/cifar100_vit_lora-4l/depthffm_lhfim_knapsack_plocal-4321_10/image_cifar100_vit_fedavg_depthffm_lhfim_knapsack_plocal-3_6_9_12-bone-4321_10_iid-noprior-s0-e1.yaml',
                        # default='experiments/ledgar_bert-4l/depthffm_fim-knapsack-4321_10/text_ledgar_bert_fedavg_depthffm_fim_knapsack-3_6_9_12-bone_iid_noprior-4321_10-s0-e1.yaml',
                        # default='experiments/natural_instruction_llama_lora-4l/0_0_0_24-4321_10/text_natural-instruction_llama-multilingual_fedavg_depthfl-0_0_0_24_iid.yaml',
                        # default='experiments/dolly15k_opt_lora-4l/0_0_0_24-4321_10/text_dolly15k_opt_fedavg_depthfl-0_0_0_24_iid.yaml',
                        # default='experiments/cifar100_vit_lora-4l/0_0_0_12-4321_10/image_cifar100_vit_fedavg_depthfl-0_0_0_12-4321_10_iid.yaml',
                        # default='experiments/cifar100_vit_lora-4l/hetlora_dropping-4321_10/image_cifar100_vit_fedavg_hetlora_dropping-4321_10_iid.yaml',
                        # default='experiments/natural_instruction_llama_lora-4l/hetlora_dropping-4321_10/text_natural-instruction_llama_fedavg_hetlora_dropping-4321_10_iid.yaml',
                        # default='experiments/natural_instruction_llama_lora-4l/fedra_dropping-4321_10/text_natural-instruction_llama_fedavg_fedra_dropping-6_12_18_24-rnd-4321_10_iid.yaml',
                        # default='experiments/natural_instruction_llama_lora-4l/flora_dropping-4321_10/text_natural-instruction_llama_fedavg_flora_dropping-4321_10_iid.yaml',
                        # default='experiments/natural_instruction_llama_lora-4l/flexlora_dropping-4321_10/text_natural-instruction_llama_fedavg_flexlora_dropping-4321_10_iid.yaml',
                        # default='experiments/ledgar_bert-4l/flexlora_dropping-4321_10/text_ledgar_bert_fedavg_flexlora_dropping-4321_10_noniid-pat_10_dir.yaml',
                        # default='experiments/dolly15k_opt_lora-4l/depthffm_lhfim_knapsack-4321_10/text_dolly15k_opt_fedavg_depthffm_lhfim_knapsack-6_12_18_24-bone_iid_noprior-4321_10-s0-e1.yaml',
                        # default='experiments/natural_instruction_llama_lora-4l/depthffm_lhfim_knapsack_comm_cost-4321_10/text_natural-instruction_llama_fedavg_depthffm_lhfim_knapsack-6_12_18_24-bone_iid_noprior-4321_10-s0-e1.yaml',
                        # default='experiments/natural_instruction_llama_lora-4l/fedra_dropping_comm_cost-4321_10/text_natural-instruction_llama_fedavg_fedra_dropping-6_12_18_24-rnd-4321_10_iid.yaml',
                        # default='experiments/natural_instruction_llama_lora-4l/hetlora_dropping_comm_cost-4321_10/text_natural-instruction_llama_fedavg_hetlora_dropping-4321_10_iid.yaml',
                        # default='experiments/natural_instruction_llama_lora-4l/flexlora_dropping_comm_cost-4321_10/text_natural-instruction_llama_fedavg_flexlora_dropping-4321_10_iid.yaml',
                        # default='experiments/dolly15k_opt_lora-4l/depthffm_lhfim_knapsack_comm_cost-4321_10/text_dolly15k_opt_fedavg_depthffm_lhfim_knapsack-6_12_18_24-bone_iid_noprior-4321_10-s0-e1.yaml',
                        # default='experiments/dolly15k_opt_lora-4l/fedra_dropping_comm_cost-4321_10/text_dolly15k_opt_fedavg_fedra_dropping-6_12_18_24-rnd-4321_10_iid.yaml',
                        # default='experiments/dolly15k_opt_lora-4l/hetlora_dropping_comm_cost-4321_10/text_dolly15k_opt_fedavg_hetlora_dropping-4321_10_iid.yaml',
                        # default='experiments/dolly15k_opt_lora-4l/flora_dropping_comm_cost-4321_10/text_dolly15k_opt_fedavg_flora_dropping-4321_10_iid.yaml',
                        # default='experiments/dolly15k_opt_lora-4l/flexlora_dropping_comm_cost-4321_10/text_dolly15k_opt_fedavg_flexlora_dropping-4321_10_iid.yaml',
                        # default='experiments/dolly15k_opt_lora-4l/depthffm_lhfim_knapsack_memory_cost-4321_10/text_dolly15k_opt_fedavg_depthffm_lhfim_knapsack-6_12_18_24-bone_iid_noprior-4321_10-s0-e1.yaml',
                        # default='experiments/dolly15k_opt_lora-4l/fedra_dropping_memory_cost-4321_10/text_dolly15k_opt_fedavg_fedra_dropping-6_12_18_24-rnd-4321_10_iid.yaml',
                        # default='experiments/sceneparse150_segformer_lora-4l/12_12_12_12-4321_10/image_sceneparse150_segformer_fedavg_depthfl-12_12_12_12-4321_10_iid.yaml',
                        # default='experiments/pascalvocseg_segformer_lora-4l/12_12_12_12-4321_10/image_pascalvocseg_segformer_fedavg_depthfl-12_12_12_12-4321_10_iid.yaml',
                        # default='experiments/pascalvocseg_segformer_lora-4l/12_12_12_12-4321_10/image_pascalvocseg_segformer_fedavg_depthfl-12_12_12_12-4321_10_noniid-pat_5_dir.yaml',
                        # default='experiments/tinyimagenet_vitL_lora-4l/0_0_2_12-tri-4321_10/image_tinyimagenet_vitL_fedavg_depthfl-0_0_2_12-tri-4321_10_iid.yaml',
                        # default='experiments/pascalvocdet_yolos_lora-4l/12_12_12_12-4321_10/image_pascalvocdet_yolos_fedavg_depthfl-12_12_12_12-4321_10_iid.yaml',
                        # default='experiments/pascalvocseg_segformer_lora-4l-20/0_0_0_12-4321_10/image_pascalvocseg_segformer_fedavg_depthfl-0_0_0_12-4321_10_iid.yaml',
                        # default='experiments/pascalvocseg_segformer_lora-4l-20/2_4_5_8-4321_10/image_pascalvocseg_segformer_fedavg_depthfl-2_4_5_8-4321_10_iid.yaml',
                        # default='experiments/pascalvocseg_segformer_lora-4l-20/depthffm_lhfim_knapsack-4321_10/image_pascalvocseg_segformer_fedavg_depthffm_lhfim_knapsack-2_4_5_8-bone_iid_noprior-4321_10-s0-e1.yaml',
                        # default='experiments/pascalvocseg_segformer_lora-4l-20/fedra_dropping-4321_10/image_pascalvocseg_segformer_fedavg_fedra_dropping-2_4_5_8-rnd-4321_10_iid.yaml',
                        # default='experiments/pascalvocseg_segformer_lora-4l-20/flora_dropping-4321_10/image_pascalvocseg_segformer_fedavg_flora_dropping-2_4_5_8-rnd-4321_10_iid.yaml',
                        # default='experiments/pascalvocseg_segformer_lora-4l-20/hetlora_dropping-4321_10/image_pascalvocseg_segformer_fedavg_hetlora_dropping-4321_10_iid.yaml',
                        # default='experiments/pascalvocseg_segformer_lora-4l-20/flexlora_dropping-4321_10/image_pascalvocseg_segformer_fedavg_flexlora_dropping-4321_10_iid.yaml',
                        # default='experiments/pascalvocdet_yolos_lora-4l/12_12_12_12-4321_10/image_pascalvocdet_yolos_fedavg_depthfl-12_12_12_12-4321_10_iid.yaml',
                        # default='experiments/pascalvocseg_segformer_lora-4l-20/depthffm_lhfim_knapsack_memory_cost-4321_10/image_pascalvocseg_segformer_fedavg_depthffm_lhfim_knapsack-2_4_5_8-bone_iid_noprior-4321_10-s0-e1.yaml',
                        default='experiments/domainnet121_vit_lora-4l/depthffm_lhfim-knapsack_memory_cost-4321_10/image_domainnet121_vit_fedavg_depthffm_lhfim_knapsack-3_6_9_12-4321_10-bone_iid_noprior-s0-e1.yaml',
                        help='method configuration')

    sys.setrecursionlimit(10000)

    meta_args = parser.parse_args()
    config_path = os.path.join('config/', meta_args.config_name)
    config = Config.fromfile(config_path)
    meta_args = merge_config(config, meta_args)

    # meta_args.device = torch.device('cuda:{}'.format(meta_args.gpu) if torch.cuda.is_available() and meta_args.gpu != -1 else 'cpu')
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    meta_args.accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
    meta_args.device = meta_args.accelerator.device
    logging.basicConfig(level=logging.INFO)
    meta_args.logger = get_logger(__name__)
    meta_args.log_path = set_log_path(meta_args)
    file_name = os.path.join(meta_args.log_path, "exp_log.txt")
    meta_args.model_save_path = os.path.join(meta_args.log_path, 'checkpoints')
    
    if meta_args.accelerator.is_local_main_process:
        f = open(file_name, 'a+')  # open file in append mode
        f.write(meta_args.log_path+'\n')
        f.close()
        file_handler = logging.FileHandler(file_name)
        meta_args.logger.logger.addHandler(file_handler)

    # for reproducibility
    score_box = []
    poisoned_ratio_box = []
    for r in range(meta_args.repeat):
        args = copy.deepcopy(meta_args)
        
        if meta_args.accelerator.is_local_main_process:
            args.logger.info('############ Case '+ str(r) + ' ############', main_process_only=True)
        torch.manual_seed(args.seed+r)
        # torch.cuda.manual_seed(args.seed+args.repeat) # avoid
        np.random.seed(args.seed+r)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        if args.method == "ffm_fedavg":
            if args.model_heterogeneity == 'depthfl': # baseline MH & MS
                best_result, metric_keys = ffm_fedavg_depthfl(args)
            elif args.model_heterogeneity == 'fedra_dropping': # FedRA
                best_result, metric_keys = ffm_fedavg_fedra_dropping(args)
            elif args.model_heterogeneity == 'hetlora_dropping': # HetLoRA
                best_result, metric_keys = ffm_fedavg_hetlora_dropping(args)
            elif args.model_heterogeneity == 'flora_dropping': # FLoRA
                best_result, metric_keys = ffm_fedavg_flora_dropping(args)
            elif args.model_heterogeneity == 'flexlora_dropping': # FlexLoRA
                best_result, metric_keys = ffm_fedavg_flexlora_dropping(args)
            elif args.model_heterogeneity == 'depthffm_lhfim_knapsack': # our method
                best_result, metric_keys = ffm_fedavg_depthffm_lhfim_knapsack(args)

            elif args.model_heterogeneity == 'depthffm_lhfim_knapsack_dig_5': # ablation
                best_result, metric_keys = depthffm_lhfim_knapsack_dig_5(args)
            elif args.model_heterogeneity == 'depthffm_lhfim_knapsack_dig_10': # ablation
                best_result, metric_keys = depthffm_lhfim_knapsack_dig_10(args)

            elif args.model_heterogeneity == 'depthffm_lhfim_knapsack_comm_cost': # our method communication cost
                best_result, metric_keys = ffm_fedavg_depthffm_lhfim_knapsack_comm_cost(args)
            elif args.model_heterogeneity == 'fedra_dropping_comm_cost': # our method communication cost
                best_result, metric_keys = ffm_fedavg_fedra_dropping_comm_cost(args)
            elif args.model_heterogeneity == 'flora_dropping_comm_cost':
                best_result, metric_keys = ffm_fedavg_flora_dropping_comm_cost(args)
            elif args.model_heterogeneity == 'hetlora_dropping_comm_cost':
                best_result, metric_keys = ffm_fedavg_hetlora_dropping_comm_cost(args)
            elif args.model_heterogeneity == 'flexlora_dropping_comm_cost':
                best_result, metric_keys = ffm_fedavg_flexlora_dropping_comm_cost(args)

            elif args.model_heterogeneity == 'depthffm_lhfim_knapsack_memory_cost': # our method communication cost
                best_result, metric_keys = ffm_fedavg_depthffm_lhfim_knapsack_memory_cost(args)
            elif args.model_heterogeneity == 'fedra_dropping_memory_cost': # our method communication cost
                best_result, metric_keys = ffm_fedavg_fedra_dropping_memory_cost(args)

            # elif args.model_heterogeneity == 'depthffm':
            #     best_result, metric_keys = ffm_fedavg_depthffm(args)     
            # elif args.model_heterogeneity == 'depthffm_fim' or args.model_heterogeneity == 'depthffm_fim_external':
            #     best_result, metric_keys = ffm_fedavg_depthffm_fim(args)
            elif args.model_heterogeneity == 'depthffm_fim_knapsack':
                best_result, metric_keys = ffm_fedavg_depthffm_fim_knapsack(args)
            elif args.model_heterogeneity == 'depthffm_hfim_knapsack':
                best_result, metric_keys = ffm_fedavg_depthffm_hfim_knapsack(args)
            elif args.model_heterogeneity == 'depthffm_lfim_knapsack':
                best_result, metric_keys = ffm_fedavg_depthffm_lfim_knapsack(args)
            elif args.model_heterogeneity == 'depthffm_lfim_dropping':
                best_result, metric_keys = ffm_fedavg_depthffm_lfim_dropping(args)
            elif args.model_heterogeneity == 'depthffm_lhfim_knapsack-STAgg': # ablation
                best_result, metric_keys = ffm_fedavg_depthffm_lhfim_knapsack_STAgg(args)
            elif args.model_heterogeneity == 'depthffm_lhfim_knapsack_plocal': # ablation
                best_result, metric_keys = ffm_fedavg_depthffm_lhfim_knapsack_plocal(args)
            elif args.model_heterogeneity == 'depthffm_fim_dropping':
                best_result, metric_keys = ffm_fedavg_depthffm_fim_dropping(args)
            elif args.model_heterogeneity == 'depthffm_fim_indicator':
                best_result, metric_keys = ffm_fedavg_depthffm_fim_indicator(args)
            elif args.model_heterogeneity == 'fedra':
                best_result, metric_keys = ffm_fedavg_fedra(args)
            elif args.model_heterogeneity == 'hetlora':
                best_result, metric_keys = ffm_fedavg_hetlora(args)
            # elif args.model_heterogeneity == 'flora': # FLoRA
            #     best_result, metric_keys = ffm_fedavg_flora(args)

        score_box = [[] for _ in range(len(metric_keys))]
        for index, (key, value) in enumerate(metric_keys.items()):
            if value == 1:
                score_box[index].append(best_result[index])
    
    for index, (key, value) in enumerate(metric_keys.items()):
        if value == 1:
            args.logger.info('repeated '+ key +' scores: ' + str(score_box[index]), main_process_only=True)
            avg_score = np.average(score_box[index])
            args.logger.info('avg of the '+ key +' scores ' + str(avg_score), main_process_only=True)
