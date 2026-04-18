# Full PascalVOCSeg
# CUDA_VISIBLE_DEVICES=1 python main.py --config_name 'experiments/pascalvocseg_segformer_lora-4l-20/8_8_8_8-4321_10/image_pascalvocseg_segformer_fedavg_depthfl-8_8_8_8-4321_10_iid.yaml'
# CUDA_VISIBLE_DEVICES=1 python main.py --config_name 'experiments/pascalvocseg_segformer_lora-4l-20/8_8_8_8-4321_10/image_pascalvocseg_segformer_fedavg_depthfl-8_8_8_8-4321_10_noniid-pat_5_dir.yaml'

# Ours
# CUDA_VISIBLE_DEVICES=1 python main.py --config_name 'experiments/pascalvocseg_segformer_lora-4l-20/depthffm_lhfim_knapsack-4321_10/image_pascalvocseg_segformer_fedavg_depthffm_lhfim_knapsack-2_4_5_8-bone_iid_noprior-4321_10-s0-e1.yaml'
# CUDA_VISIBLE_DEVICES=1 python main.py --config_name 'experiments/pascalvocseg_segformer_lora-4l-20/depthffm_lhfim_knapsack-4321_10/image_pascalvocseg_segformer_fedavg_depthffm_lhfim_knapsack-2_4_5_8-bone_noniid-pat_5_dir_10-s0-e1.yaml'

# Exclusive Learning, Memory Hogger
# CUDA_VISIBLE_DEVICES=1 python main.py --config_name 'experiments/pascalvocseg_segformer_lora-4l-20/0_0_0_8-4321_10/image_pascalvocseg_segformer_fedavg_depthfl-0_0_0_8-4321_10_iid.yaml'
# CUDA_VISIBLE_DEVICES=1 python main.py --config_name 'experiments/pascalvocseg_segformer_lora-4l-20/0_0_0_8-4321_10/image_pascalvocseg_segformer_fedavg_depthfl-0_0_0_8-4321_10_noniid-pat_5_dir.yaml'

# Memory Savor
# CUDA_VISIBLE_DEVICES=1 python main.py --config_name 'experiments/pascalvocseg_segformer_lora-4l-20/2_4_5_8-4321_10/image_pascalvocseg_segformer_fedavg_depthfl-2_4_5_8-4321_10_iid.yaml'
# CUDA_VISIBLE_DEVICES=1 python main.py --config_name 'experiments/pascalvocseg_segformer_lora-4l-20/2_4_5_8-4321_10/image_pascalvocseg_segformer_fedavg_depthfl-2_4_5_8-4321_10_noniid-pat_5_dir.yaml'

# FedRA
# CUDA_VISIBLE_DEVICES=1 python main.py --config_name 'experiments/pascalvocseg_segformer_lora-4l-20/fedra_dropping-4321_10/image_pascalvocseg_segformer_fedavg_fedra_dropping-2_4_5_8-rnd-4321_10_iid.yaml'
# CUDA_VISIBLE_DEVICES=1 python main.py --config_name 'experiments/pascalvocseg_segformer_lora-4l-20/fedra_dropping-4321_10/image_pascalvocseg_segformer_fedavg_fedra_dropping-2_4_5_8-rnd-4321_10_noniid-pat_5_dir.yaml'

# FLoRA
# CUDA_VISIBLE_DEVICES=1 python main.py --config_name 'experiments/pascalvocseg_segformer_lora-4l-20/flora_dropping-4321_10/image_pascalvocseg_segformer_fedavg_flora_dropping-2_4_5_8-rnd-4321_10_iid.yaml'
# CUDA_VISIBLE_DEVICES=1 python main.py --config_name 'experiments/pascalvocseg_segformer_lora-4l-20/flora_dropping-4321_10/image_pascalvocseg_segformer_fedavg_flora_dropping-2_4_5_8-rnd-4321_10_noniid-pat_5_dir.yaml'

# HETLoRA
# CUDA_VISIBLE_DEVICES=1 python main.py --config_name 'experiments/pascalvocseg_segformer_lora-4l-20/hetlora_dropping-4321_10/image_pascalvocseg_segformer_fedavg_hetlora_dropping-4321_10_iid.yaml'
# CUDA_VISIBLE_DEVICES=1 python main.py --config_name 'experiments/pascalvocseg_segformer_lora-4l-20/hetlora_dropping-4321_10/image_pascalvocseg_segformer_fedavg_hetlora_dropping-4321_10_noniid-pat_5_dir.yaml'

# FlexLoRA
# CUDA_VISIBLE_DEVICES=1 python main.py --config_name 'experiments/pascalvocseg_segformer_lora-4l-20/flexlora_dropping-4321_10/image_pascalvocseg_segformer_fedavg_flexlora_dropping-4321_10_iid.yaml'
# CUDA_VISIBLE_DEVICES=1 python main.py --config_name 'experiments/pascalvocseg_segformer_lora-4l-20/flexlora_dropping-4321_10/image_pascalvocseg_segformer_fedavg_flexlora_dropping-4321_10_noniid-pat_5_dir.yaml'
