import numpy as np
import os
import dill
import torch
import random
import json
import torchvision
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
# from datasets import load_dataset
import datasets as hugging_face_dataset
from transformers import AutoTokenizer, default_data_collator
from tqdm import tqdm
import datasets
from datasets import load_dataset
from torchvision.transforms import (
    CenterCrop,
    Compose,
    Normalize,
    RandomHorizontalFlip,
    RandomResizedCrop,
    Resize,
    ToTensor,
    Grayscale
)
from torchvision.transforms import ColorJitter
from transformers import AutoImageProcessor
from transformers import AutoModelForObjectDetection
from transformers import AutoTokenizer, DataCollatorWithPadding
from .noniid_patitioner import ClassWisePartitioner
import concurrent.futures
from functools import partial
from PIL import Image
import pandas as pd
from collections import defaultdict
import json
import os.path as osp
from typing import Union
import io, requests

import os, dill, numpy as np, torch
from PIL import Image
from collections import Counter, defaultdict
from datasets import load_dataset, DatasetDict
from transformers import AutoImageProcessor

class Prompter(object):
    __slots__ = ("template", "_verbose")

    def __init__(self, template_name: str = "", verbose: bool = False):
        self._verbose = verbose
        if not template_name:
            # Enforce the default here, so the constructor can be called with '' and will not break.
            template_name = "alpaca"
        file_name = osp.join("templates", f"{template_name}.json")
        if not osp.exists(file_name):
            raise ValueError(f"Can't read {file_name}")
        with open(file_name) as fp:
            self.template = json.load(fp)
        if self._verbose:
            print(
                f"Using prompt template {template_name}: {self.template['description']}"
            )

    def generate_prompt(
        self,
        instruction: str,
        input: Union[None, str] = None,
        label: Union[None, str] = None,
    ) -> str:
        # returns the full prompt from instruction and optional input
        # if a label (=response, =output) is provided, it's also appended.
        if input:
            res = self.template["prompt_input"].format(
                instruction=instruction, input=input
            )
        else:
            res = self.template["prompt_no_input"].format(
                instruction=instruction
            )
        if label:
            res = f"{res}{label}"
        if self._verbose:
            print(res)
        return res

    def get_response(self, output: str) -> str:
        return output.split(self.template["response_split"])[1].strip()

class custom_subset(Dataset):
    """
    Subset of a dataset at specified indices.

    Arguments:
        dataset (Dataset): The subset Dataset
        indices (sequence): Indices in the whole set selected for subset
        labels(sequence) : targets as required for the indices. will be the same length as indices
    """
    def __init__(self, dataset, labels):
        self.dataset = dataset
        self.targets = labels
    def __getitem__(self, idx):
        image = self.dataset[idx][0]
        target = self.targets[idx]
        return (image, target)

    def __len__(self):
        return len(self.targets)

# split for federated settings
class DatasetSplit(Dataset):
    def __init__(self, dataset, idxs, args):
        self.dataset = dataset
        self.idxs = list(idxs)
        self.args = args

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        if self.dataset.config_name == 'twitter_complaints':
            batch = {
                'input_ids': torch.tensor(self.dataset['input_ids'][self.idxs[item]]),
                'attention_mask': torch.tensor(self.dataset['attention_mask'][self.idxs[item]]),
                'labels': torch.tensor(self.dataset['labels'][self.idxs[item]])
            }
            return batch
        elif self.args.dataset == 'femnist':
            data_item = self.dataset[int(self.idxs[item])]
            image = data_item['image']
            label = data_item['label']
            pixel_values = data_item['pixel_values']
            return image, label, pixel_values
        elif self.args.dataset == 'cifar10':
            data_item = self.dataset[int(self.idxs[item])]
            image = data_item['img']
            label = data_item['label']
            pixel_values = data_item['pixel_values']
            return image, label, pixel_values
        elif self.args.dataset == 'cifar100':
            data_item = self.dataset[int(self.idxs[item])]
            image = data_item['img']
            label = data_item['fine_label']
            pixel_values = data_item['pixel_values']
            return image, label, pixel_values
        elif self.args.dataset == 'zh-plus/tiny-imagenet':
            data_item = self.dataset[int(self.idxs[item])]
            image = data_item['image']
            label = data_item['label']
            pixel_values = data_item['pixel_values']
            return image, label, pixel_values
        elif self.args.dataset == 'domainnet121':
            data_item = self.dataset[int(self.idxs[item])]
            image = data_item['image']
            label = data_item['label']
            pixel_values = data_item['pixel_values']
            return image, label, pixel_values
        elif self.args.dataset == 'danjacobellis/scene_parse_150':
            data_item = self.dataset[int(self.idxs[item])]
            label = data_item['labels']
            pixel_values = data_item['pixel_values']
            # scene_category = data_item['scene_category']
            return {"pixel_values": pixel_values, "labels": label}
        elif self.args.dataset == 'TNILab/pascal_voc_seg_train_val':
            data_item = self.dataset[int(self.idxs[item])]
            label = data_item['labels']
            pixel_values = data_item['pixel_values']
            # scene_category = data_item['scene_category']
            return {"pixel_values": pixel_values, "labels": label}
        elif self.args.dataset == 'sst2' or self.args.dataset == 'qqp' or self.args.dataset == 'qnli' or self.args.dataset == 'ledgar':
            data_item = self.dataset[int(self.idxs[item])]
            input_ids = data_item['input_ids']
            labels = data_item['labels']
            token_type_ids = data_item['token_type_ids']
            attention_mask = data_item['attention_mask']
            return {"input_ids": input_ids, "labels": labels, 'token_type_ids': token_type_ids, 'attention_mask': attention_mask}
        elif 'belebele' in self.args.dataset:
            data_item = self.dataset[int(self.idxs[item])]
            input_ids = data_item['input_ids']
            correct_answer_num = data_item['correct_answer_num']
            token_type_ids = data_item['token_type_ids']
            attention_mask = data_item['attention_mask']
            return {"input_ids": input_ids, 
                    'correct_answer_num': correct_answer_num,
                    'token_type_ids': token_type_ids,
                    'attention_mask': attention_mask}
        elif 'natural_instruction' in self.args.dataset:
            data_item = self.dataset[int(self.idxs[item])]
            return {
                "input_ids": data_item['input_ids'],
                # "token_type_ids": data_item['token_type_ids'],
                "attention_mask": data_item['attention_mask'],
                "labels": data_item['labels'],
                # "category": data_item['category'],
                # "instruction": data_item['instruction'],
                # "input": data_item["input"],
                # "output": data_item["output"]
            }
        elif 'dolly15k' in self.args.dataset:
            data_item = self.dataset[int(self.idxs[item])]
            return {
                "input_ids": data_item['input_ids'],
                # "token_type_ids": data_item['token_type_ids'],
                "attention_mask": data_item['attention_mask'],
                "labels": data_item['labels'],
                # "category": data_item['category'],
                # "instruction": data_item['instruction'],
                # "input": data_item["input"],
                # "output": data_item["output"]
            }
        else:
            image, label = self.dataset[self.idxs[item]]
            return image, label

def merge_columns(example):
    example["prediction"] = example["quote"] + " ->: " + str(example["labels"])
    return example

def merge_columns_test(example):
    example["prediction"] = example["quote"] + " ->: "
    return 

################################### data setup ########################################
def load_partition(args):
    dict_users = []
    # read dataset
    if args.dataset == 'cifar100':
        path = './data/dataset/cifar100'
        dataset = load_dataset("cifar100", keep_in_memory=True)
        args.labels = dataset['train'].features["fine_label"].names
        args.label2id, args.id2label = dict(), dict()
        for i, label in enumerate(args.labels):
            args.label2id[label] = i
            args.id2label[i] = label

        image_processor = AutoImageProcessor.from_pretrained('google/vit-base-patch16-224-in21k')
        normalize = Normalize(mean=image_processor.image_mean, std=image_processor.image_std)
        if args.model == 'google/vit-base-patch16-224-in21k':
            train_transforms = Compose(
                [
                    RandomResizedCrop(image_processor.size["height"]),
                    RandomHorizontalFlip(),
                    # Grayscale(),
                    ToTensor(),
                    normalize,
                ]
            )

            val_transforms = Compose(
                [
                    Resize(image_processor.size["height"]),
                    ToTensor(),
                    normalize,
                ]
            )


            proxy_transforms = Compose(
                [
                    Resize((image_processor.size["height"], image_processor.size["width"])),
                    ToTensor(),
                    normalize,
                ]
            )
        else:
            train_transforms = Compose(
                [
                    # RandomResizedCrop(image_processor.size["height"]),
                    RandomResizedCrop((32, 32)),
                    RandomHorizontalFlip(),
                    # Grayscale(),
                    ToTensor(),
                    normalize,
                ]
            )

            val_transforms = Compose(
                [
                    # Resize(image_processor.size["height"]),
                    Resize((32, 32)),
                    ToTensor(),
                    normalize,
                ]
            )

        def preprocess_train(example_batch):
            """Apply train_transforms across a batch."""
            example_batch["pixel_values"] = [train_transforms(image.convert("RGB")) for image in example_batch["img"]]
            return example_batch

        def preprocess_val(example_batch):
            """Apply val_transforms across a batch."""
            example_batch["pixel_values"] = [val_transforms(image.convert("RGB")) for image in example_batch["img"]]
            return example_batch
        
        def preprocess_proxy(example_batch):
            """Apply val_transforms across a batch."""
            example_batch["pixel_values"] = [proxy_transforms(image.convert("RGB")) for image in example_batch["img"]]
            return example_batch
        
        if 'depthffm_fim' in args.model_heterogeneity or 'depthffm_hfim' in args.model_heterogeneity or 'depthffm_lgfim' in args.model_heterogeneity:
            if args.model_heterogeneity == 'depthffm_fim_knapsack' or args.model_heterogeneity == 'depthffm_fim_dropping' or args.model_heterogeneity == 'depthffm_fim_indicator' or args.model_heterogeneity == 'depthffm_hfim_knapsack' or args.model_heterogeneity == 'depthffm_lgfim_knapsack':
                # FIM dataset
                dataset_fim = dataset['train'] 
                selected_indices_fim = []
                #############
                ## uniform ##
                #############
                '''
                # Get the unique fine labels and their counts
                labels_count_fim = defaultdict(int)
                for label in dataset_fim['fine_label']:
                    labels_count_fim[label] += 1
                # Determine the number of samples to select from each category (0.2% of the count)
                num_samples_per_category_fim = {label: int(0.002 * count) for label, count in labels_count_fim.items()}
                # Randomly select samples from each category
                for label, count in num_samples_per_category_fim.items():
                    indices_fim = np.where(np.array(dataset_fim['fine_label']) == label)[0]
                    selected_indices_fim.extend(np.random.choice(indices_fim, count, replace=False))
                '''
                #############
                ## random ###
                #############
                selected_indices_fim.extend(np.random.choice(list(range(len(dataset_fim))), 100, replace=False))
                args.logger.info('selected_indices_fim:')
                args.logger.info(selected_indices_fim)
                # Create the subset dataset
                dataset_fim = dataset_fim.select(selected_indices_fim)
                # remove overlap
                dataset['train'] = dataset['train'].select(list(set(range(len(dataset['train']))) - set(selected_indices_fim)))
                
                dataset_fim = dataset_fim.with_transform(preprocess_val)

            elif args.model_heterogeneity == 'depthffm_fim_external':
                #############
                ## proxy ####
                #############
                dataset_fim = load_dataset('TNILab/cifar100_proxydata')
                dataset_fim = dataset_fim.rename_column('label', 'fine_label')
                dataset_fim = dataset_fim.rename_column('image', 'img')
                dataset_fim = dataset_fim['train']

                dataset_fim = dataset_fim.with_transform(preprocess_proxy)

        dataset_train = dataset["train"].with_transform(preprocess_train)
        dataset_test = dataset["test"].with_transform(preprocess_val)
        
        args.num_classes = 100

        pik_path = os.path.join(path,'cifar100_dict_users.pik')
        if os.path.isfile(pik_path):
            with open(pik_path, 'rb') as f: 
                dict_users = dill.load(f) 
        if len(dict_users) < 1:
            if args.iid:
                dict_users = iid(dataset_train, args.num_users)
                if args.freeze_datasplit:
                    with open(pik_path, 'wb') as f: 
                        dill.dump(dict_users, f)
            else:
                if args.noniid_type == 'pathological':
                    least_samples = 10 if args.pat_num_cls > 3 else 16
                    split = ClassWisePartitioner(rng=np.random.RandomState(2),
                                                 n_class_per_share=args.pat_num_cls,
                                                 min_n_sample_per_share=least_samples,
                                                 partition_mode=args.partition_mode,
                                                 verbose=True)
                    _tr_labels = dataset['train']['fine_label']  # labels in the original order
                    args._idx_by_user, _user_ids_by_cls = split(_tr_labels, args.num_users,
                                                        return_user_ids_by_class=True)
                    print(f" train split size: {[len(idxs) for idxs in args._idx_by_user]}")
                    args._tr_labels = np.array(_tr_labels)
                    print(f"    | train classes: "
                        f"{[f'{np.unique(args._tr_labels[idxs]).tolist()}' for idxs in args._idx_by_user]}")
                    dict_users = {index: set(inner_list) for index, inner_list in enumerate(args._idx_by_user)}
                elif args.noniid_type == 'dirichlet':
                    least_samples = 50
                    N = len(dataset['train'])
                    K = args.num_classes
                    dataidx_map = {}
                    min_size = 0
                    assigned_ids = []
                    idx_batch = [[] for _ in range(args.num_users)]

                    if args.partition_mode == 'dir':
                        while min_size < least_samples:
                            for k in range(K):
                                idx_k = np.where(np.array(dataset['train']['fine_label']) == k)[0]
                                np.random.shuffle(idx_k)
                                proportions = np.random.dirichlet(np.repeat(args.dir_cls_alpha, args.num_users))
                                proportions = np.array([p*(len(idx_j)<N/args.num_users) for p,idx_j in zip(proportions,idx_batch)])
                                proportions = proportions/proportions.sum()
                                proportions = (np.cumsum(proportions)*len(idx_k)).astype(int)[:-1]
                                idx_batch = [idx_j + idx.tolist() for idx_j,idx in zip(idx_batch,np.split(idx_k,proportions))]
                                min_size = min([len(idx_j) for idx_j in idx_batch])
                    elif args.partition_mode == 'uni':
                        for i in tqdm(range(args.num_users), total=args.num_users):
                            weights = torch.zeros(N)
                            proportions = np.random.dirichlet(np.repeat(args.dir_cls_alpha, K))
                            for k in range(K):
                                idx_k = np.where(np.array(dataset['train']['fine_label']) == k)[0]
                                weights[idx_k]=proportions[k]
                            weights[assigned_ids] = 0.0
                            idx_batch[i] = (torch.multinomial(weights, int(N/args.num_users), replacement=False)).tolist()
                            assigned_ids+=idx_batch[i]

                    for j in range(args.num_users):
                        np.random.shuffle(idx_batch[j])
                        dataidx_map[j] = idx_batch[j]
                    
                    args._idx_by_user = [dataidx_map[key] for key in dataidx_map]
                    
                    print(f" train split size: {[len(idxs) for idxs in args._idx_by_user]}")
                    args._tr_labels = np.array(dataset['train']['fine_label'])
                    print(f"    | train classes: "
                        f"{[f'{np.unique(args._tr_labels[idxs]).tolist()}' for idxs in args._idx_by_user]}")
                    dict_users = {index: set(inner_list) for index, inner_list in enumerate(args._idx_by_user)}

                # dict_users = noniid_arrow(dataset_train, num_users=args.num_users, class_num=args.noniid_num_cls, iid_data_amplify=args.noniid_data_amplify)
                if args.freeze_datasplit:
                    with open(pik_path, 'wb') as f: 
                        dill.dump(dict_users, f)

    elif args.dataset == 'zh-plus/tiny-imagenet':
        path = './data/dataset/tiny-imagenet'
        dataset = load_dataset("zh-plus/tiny-imagenet", keep_in_memory=True)
        args.labels = dataset['train'].features["label"].names
        args.label2id, args.id2label = dict(), dict()
        for i, label in enumerate(args.labels):
            args.label2id[label] = i
            args.id2label[i] = label

        image_processor = AutoImageProcessor.from_pretrained('google/vit-large-patch16-224-in21k')
        normalize = Normalize(mean=image_processor.image_mean, std=image_processor.image_std)
        if args.model == 'google/vit-large-patch16-224-in21k':
            train_transforms = Compose(
                [
                    RandomResizedCrop(image_processor.size["height"]),
                    RandomHorizontalFlip(),
                    # Grayscale(),
                    ToTensor(),
                    normalize,
                ]
            )

            val_transforms = Compose(
                [
                    Resize(image_processor.size["height"]),
                    ToTensor(),
                    normalize,
                ]
            )


            proxy_transforms = Compose(
                [
                    Resize((image_processor.size["height"], image_processor.size["width"])),
                    ToTensor(),
                    normalize,
                ]
            )
        else:
            train_transforms = Compose(
                [
                    # RandomResizedCrop(image_processor.size["height"]),
                    RandomResizedCrop((32, 32)),
                    RandomHorizontalFlip(),
                    # Grayscale(),
                    ToTensor(),
                    normalize,
                ]
            )

            val_transforms = Compose(
                [
                    # Resize(image_processor.size["height"]),
                    Resize((32, 32)),
                    ToTensor(),
                    normalize,
                ]
            )

        def preprocess_train(example_batch):
            """Apply train_transforms across a batch."""
            example_batch["pixel_values"] = [train_transforms(image.convert("RGB")) for image in example_batch["image"]]
            return example_batch

        def preprocess_val(example_batch):
            """Apply val_transforms across a batch."""
            example_batch["pixel_values"] = [val_transforms(image.convert("RGB")) for image in example_batch["image"]]
            return example_batch
        
        def preprocess_proxy(example_batch):
            """Apply val_transforms across a batch."""
            example_batch["pixel_values"] = [proxy_transforms(image.convert("RGB")) for image in example_batch["image"]]
            return example_batch
        
        if 'depthffm_fim' in args.model_heterogeneity or 'depthffm_hfim' in args.model_heterogeneity or 'depthffm_lgfim' in args.model_heterogeneity:
            if args.model_heterogeneity == 'depthffm_fim_knapsack' or args.model_heterogeneity == 'depthffm_fim_dropping' or args.model_heterogeneity == 'depthffm_fim_indicator' or args.model_heterogeneity == 'depthffm_hfim_knapsack' or args.model_heterogeneity == 'depthffm_lgfim_knapsack':
                # FIM dataset
                dataset_fim = dataset['train'] 
                selected_indices_fim = []
                #############
                ## uniform ##
                #############
                '''
                # Get the unique fine labels and their counts
                labels_count_fim = defaultdict(int)
                for label in dataset_fim['fine_label']:
                    labels_count_fim[label] += 1
                # Determine the number of samples to select from each category (0.2% of the count)
                num_samples_per_category_fim = {label: int(0.002 * count) for label, count in labels_count_fim.items()}
                # Randomly select samples from each category
                for label, count in num_samples_per_category_fim.items():
                    indices_fim = np.where(np.array(dataset_fim['fine_label']) == label)[0]
                    selected_indices_fim.extend(np.random.choice(indices_fim, count, replace=False))
                '''
                #############
                ## random ###
                #############
                selected_indices_fim.extend(np.random.choice(list(range(len(dataset_fim))), 100, replace=False))
                args.logger.info('selected_indices_fim:')
                args.logger.info(selected_indices_fim)
                # Create the subset dataset
                dataset_fim = dataset_fim.select(selected_indices_fim)
                # remove overlap
                dataset['train'] = dataset['train'].select(list(set(range(len(dataset['train']))) - set(selected_indices_fim)))
                
                dataset_fim = dataset_fim.with_transform(preprocess_val)

            elif args.model_heterogeneity == 'depthffm_fim_external':
                #############
                ## proxy ####
                #############
                raise NotImplementedError

        dataset_train = dataset["train"].with_transform(preprocess_train)
        dataset_test = dataset["valid"].with_transform(preprocess_val)
        
        args.num_classes = 200

        pik_path = os.path.join(path,'tiny_imagenet_dict_users.pik')
        if os.path.isfile(pik_path):
            with open(pik_path, 'rb') as f: 
                dict_users = dill.load(f) 
        if len(dict_users) < 1:
            if args.iid:
                dict_users = iid(dataset_train, args.num_users)
                if args.freeze_datasplit:
                    with open(pik_path, 'wb') as f: 
                        dill.dump(dict_users, f)
            else:
                if args.noniid_type == 'pathological':
                    least_samples = 10 if args.pat_num_cls > 3 else 16
                    split = ClassWisePartitioner(rng=np.random.RandomState(2),
                                                 n_class_per_share=args.pat_num_cls,
                                                 min_n_sample_per_share=least_samples,
                                                 partition_mode=args.partition_mode,
                                                 verbose=True)
                    _tr_labels = dataset['train']['label']  # labels in the original order
                    args._idx_by_user, _user_ids_by_cls = split(_tr_labels, args.num_users,
                                                        return_user_ids_by_class=True)
                    print(f" train split size: {[len(idxs) for idxs in args._idx_by_user]}")
                    args._tr_labels = np.array(_tr_labels)
                    print(f"    | train classes: "
                        f"{[f'{np.unique(args._tr_labels[idxs]).tolist()}' for idxs in args._idx_by_user]}")
                    dict_users = {index: set(inner_list) for index, inner_list in enumerate(args._idx_by_user)}
                elif args.noniid_type == 'dirichlet':
                    least_samples = 50
                    N = len(dataset['train'])
                    K = args.num_classes
                    dataidx_map = {}
                    min_size = 0
                    assigned_ids = []
                    idx_batch = [[] for _ in range(args.num_users)]

                    if args.partition_mode == 'dir':
                        while min_size < least_samples:
                            for k in range(K):
                                idx_k = np.where(np.array(dataset['train']['label']) == k)[0]
                                np.random.shuffle(idx_k)
                                proportions = np.random.dirichlet(np.repeat(args.dir_cls_alpha, args.num_users))
                                proportions = np.array([p*(len(idx_j)<N/args.num_users) for p,idx_j in zip(proportions,idx_batch)])
                                proportions = proportions/proportions.sum()
                                proportions = (np.cumsum(proportions)*len(idx_k)).astype(int)[:-1]
                                idx_batch = [idx_j + idx.tolist() for idx_j,idx in zip(idx_batch,np.split(idx_k,proportions))]
                                min_size = min([len(idx_j) for idx_j in idx_batch])
                    elif args.partition_mode == 'uni':
                        for i in tqdm(range(args.num_users), total=args.num_users):
                            weights = torch.zeros(N)
                            proportions = np.random.dirichlet(np.repeat(args.dir_cls_alpha, K))
                            for k in range(K):
                                idx_k = np.where(np.array(dataset['train']['label']) == k)[0]
                                weights[idx_k]=proportions[k]
                            weights[assigned_ids] = 0.0
                            idx_batch[i] = (torch.multinomial(weights, int(N/args.num_users), replacement=False)).tolist()
                            assigned_ids+=idx_batch[i]

                    for j in range(args.num_users):
                        np.random.shuffle(idx_batch[j])
                        dataidx_map[j] = idx_batch[j]
                    
                    args._idx_by_user = [dataidx_map[key] for key in dataidx_map]
                    
                    print(f" train split size: {[len(idxs) for idxs in args._idx_by_user]}")
                    args._tr_labels = np.array(dataset['train']['label'])
                    print(f"    | train classes: "
                        f"{[f'{np.unique(args._tr_labels[idxs]).tolist()}' for idxs in args._idx_by_user]}")
                    dict_users = {index: set(inner_list) for index, inner_list in enumerate(args._idx_by_user)}

                # dict_users = noniid_arrow(dataset_train, num_users=args.num_users, class_num=args.noniid_num_cls, iid_data_amplify=args.noniid_data_amplify)
                if args.freeze_datasplit:
                    with open(pik_path, 'wb') as f: 
                        dill.dump(dict_users, f)

    elif args.dataset == 'domainnet121':
        path = './data/dataset/domainnet121'
        dataset = load_dataset("TNILab/DomainNet_FL", keep_in_memory=True)
        args.labels = dataset['train'].features["label"].names
        args.label2id, args.id2label = dict(), dict()
        for i, label in enumerate(args.labels):
            args.label2id[label] = i
            args.id2label[i] = label

        image_processor = AutoImageProcessor.from_pretrained('google/vit-base-patch16-224-in21k')
        normalize = Normalize(mean=image_processor.image_mean, std=image_processor.image_std)
        if args.model == 'google/vit-base-patch16-224-in21k':
            train_transforms = Compose(
                [
                    RandomResizedCrop((image_processor.size["height"], image_processor.size["width"])),
                    RandomHorizontalFlip(),
                    # Grayscale(),
                    ToTensor(),
                    normalize,
                ]
            )

            val_transforms = Compose(
                [
                    Resize((image_processor.size["height"], image_processor.size["width"])),
                    ToTensor(),
                    normalize,
                ]
            )
        else:
            train_transforms = Compose(
                [
                    # RandomResizedCrop(image_processor.size["height"]),
                    RandomResizedCrop((32, 32)),
                    RandomHorizontalFlip(),
                    # Grayscale(),
                    ToTensor(),
                    normalize,
                ]
            )

            val_transforms = Compose(
                [
                    # Resize(image_processor.size["height"]),
                    Resize((32, 32)),
                    ToTensor(),
                    normalize,
                ]
            )
        
        def preprocess_train(example_batch):
            """Apply train_transforms across a batch."""
            example_batch["pixel_values"] = [train_transforms(image.convert("RGB")) for image in example_batch["image"]]
            return example_batch

        def preprocess_val(example_batch):
            """Apply val_transforms across a batch."""
            example_batch["pixel_values"] = [val_transforms(image.convert("RGB")) for image in example_batch["image"]]
            return example_batch
        
        if 'depthffm_fim' in args.model_heterogeneity or 'depthffm_hfim' in args.model_heterogeneity or 'depthffm_lgfim' in args.model_heterogeneity:
            if args.model_heterogeneity == 'depthffm_fim_knapsack' or args.model_heterogeneity == 'depthffm_fim_dropping' or args.model_heterogeneity == 'depthffm_fim_indicator' or args.model_heterogeneity == 'depthffm_hfim_knapsack' or args.model_heterogeneity == 'depthffm_lgfim_knapsack':
                # FIM dataset
                dataset_fim = dataset['train'] # full test dataset, we then use 10% of them which distributed uniformly on each category
                selected_indices_fim = []
                #############
                ## uniform ##
                #############  
                '''
                # Get the unique fine labels and their counts
                labels_count_fim = defaultdict(int)
                for label in dataset_fim['label']:
                    labels_count_fim[label] += 1
                # Determine the number of samples to select from each category (0.2% of the count)
                num_samples_per_category_fim = {label: int(0.002 * count) for label, count in labels_count_fim.items()}
                # Randomly select samples from each category
                selected_indices_fim = []
                for label, count in num_samples_per_category_fim.items():
                    indices_fim = np.where(np.array(dataset_fim['label']) == label)[0]
                    selected_indices_fim.extend(np.random.choice(indices_fim, count, replace=False))
                '''
                #############
                ## random ###
                #############
                # selected_indices_fim.extend(np.random.choice(list(range(len(dataset_fim))), 1000, replace=False))
                selected_indices_fim.extend(np.random.choice(list(range(len(dataset_fim))), 50, replace=False))
                args.logger.info('selected_indices_fim:')
                args.logger.info(selected_indices_fim)
                # Create the subset dataset
                dataset_fim = dataset_fim.select(selected_indices_fim)
                # remove overlap
                dataset['train'] = dataset['train'].select(list(set(range(len(dataset['train']))) - set(selected_indices_fim)))
            
            elif args.model_heterogeneity == 'depthffm_fim_external':
                #############
                ## proxy ####
                #############
                dataset_fim = load_dataset('TNILab/domainnet121_proxydata')
                dataset_fim = dataset_fim['train']

        dataset_train = dataset["train"].with_transform(preprocess_train)
        dataset_test = dataset["test"].with_transform(preprocess_val)
        if 'depthffm_fim' in args.model_heterogeneity or 'depthffm_hfim' in args.model_heterogeneity:
            dataset_fim = dataset_fim.with_transform(preprocess_val)

        args.num_classes = 121

        pik_path = os.path.join(path,'domainnet121_dict_users.pik')
        if os.path.isfile(pik_path):
            with open(pik_path, 'rb') as f: 
                dict_users = dill.load(f) 
        if len(dict_users) < 1:
            if args.iid:
                dict_users = iid(dataset_train, args.num_users)

                if args.freeze_datasplit:
                    with open(pik_path, 'wb') as f: 
                        dill.dump(dict_users, f)
            else:
                if args.noniid_type == 'pathological':
                    least_samples = 2 if args.pat_num_cls > 3 else 1
                    if hasattr(args, 'num_domain_per_client'):
                        split = ClassWisePartitioner(rng=np.random.RandomState(2),
                                                    n_class_per_share=args.pat_num_cls,
                                                    min_n_sample_per_share=least_samples,
                                                    n_domain_per_share=args.num_domain_per_client,
                                                    verbose=True)
                    else:
                        split = ClassWisePartitioner(rng=np.random.RandomState(2),
                                                    n_class_per_share=args.pat_num_cls,
                                                    min_n_sample_per_share=least_samples,
                                                    partition_mode=args.partition_mode,
                                                    verbose=True)
                    _tr_labels = dataset['train']['label']  # labels in the original order
                    _tr_domains = dataset['train']['domain']
                    args._idx_by_user, _user_ids_by_cls = split(_tr_labels, args.num_users,
                                                        return_user_ids_by_class=True, domains=_tr_domains)
                    print(f" train split size: {[len(idxs) for idxs in args._idx_by_user]}")
                    args._tr_labels = np.array(_tr_labels)
                    print(f"    | train classes: "
                        f"{[f'{np.unique(args._tr_labels[idxs]).tolist()}' for idxs in args._idx_by_user]}")
                    dict_users = {index: set(inner_list) for index, inner_list in enumerate(args._idx_by_user)}

                # dict_users = noniid_arrow(dataset_train, num_users=args.num_users, class_num=args.noniid_num_cls, iid_data_amplify=args.noniid_data_amplify)
                if args.freeze_datasplit:
                    with open(pik_path, 'wb') as f: 
                        dill.dump(dict_users, f)
    
    elif args.dataset == 'danjacobellis/scene_parse_150':
        path = './data/dataset/scene_parse_150'
        dataset = load_dataset("zhoubolei/scene_parse_150", "scene_parsing", keep_in_memory=True)
        args.labels = dataset['train'].features["scene_category"].names
        
        csv = requests.get("https://raw.githubusercontent.com/CSAILVision/sceneparsing/master/objectInfo150.csv").text
        df = pd.read_csv(io.StringIO(csv))
        
        '''
        import numpy as np
        import matplotlib.pyplot as plt
        import matplotlib.patheffects as pe
        from PIL import Image
        import pandas as pd, io, requests, re

        # ==== 读取第 1 张 ====
        ex = dataset["train"][0]
        img = np.array(ex["image"])                   # H,W,3
        mask = np.array(ex["annotation"], np.uint8)   # H,W

        # ==== 读取 ADE20K 150 类定义，构建 0-based 映射 ====
        csv = requests.get("https://raw.githubusercontent.com/CSAILVision/sceneparsing/master/objectInfo150.csv").text
        df  = pd.read_csv(io.StringIO(csv))
        id2label = {i: df.loc[df["Idx"] == i, "Name"].values[0] for i in range(1,151)}

        IGNORE_INDEX = 255

        # ==== 这张图里出现了哪些类 ====
        uniq = np.unique(mask)
        present = [int(c) for c in uniq if c != IGNORE_INDEX]
        present.sort()

        # ==== 给每个类分配颜色（固定调色板） ====
        # 可替换为 ADE20K 官方调色板，这里用 matplotlib tab20 演示
        cmap = plt.cm.get_cmap("tab20", 20)
        id2color = {}
        for i, cid in enumerate(present):
            col = (np.array(cmap(i % 20)[:3]) * 255).astype(np.uint8)
            id2color[cid] = tuple(col.tolist())

        # ==== 生成彩色 mask 与叠加图 ====
        color_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
        for cid, col in id2color.items():
            color_mask[mask == cid] = col

        alpha = 0.5
        overlay = (img * (1 - alpha) + color_mask * alpha).astype(np.uint8)

        # ==== 在每个类的“质心”位置写文本标签 ====
        def put_label(ax, yx, text):
            y, x = yx
            ax.text(
                x, y, text,
                fontsize=10, weight="bold", color="white", ha="center", va="center",
                path_effects=[pe.withStroke(linewidth=2.5, foreground="black")]
            )

        fig = plt.figure(figsize=(16,6))

        # 左：叠加图并在图上写标签
        ax1 = fig.add_subplot(1,2,1)
        ax1.imshow(overlay)
        ax1.set_title("Overlay with labels")
        ax1.axis("off")

        for cid in present:
            ys, xs = np.where(mask == cid)
            if ys.size == 0: 
                continue
            # 质心（简单平均）。有时候会落在边缘，小偏一点更清晰：
            cy, cx = int(ys.mean()), int(xs.mean())
            name = id2label.get(cid, f"cls_{cid}")
            put_label(ax1, (cy, cx), name.split(";")[0])  # 只取主名；想显示全名可去掉 split

        # 右：图例（颜色 + 文本）
        ax2 = fig.add_subplot(1,2,2)
        ax2.axis("off")
        ax2.set_title("Legend (classes present)")
        y0 = 0.98
        dy = 0.045
        for i, cid in enumerate(present[:25]):  # 最多展示 25 个，太多会溢出
            y = y0 - i*dy
            if y < 0.02: break
            col = np.array(id2color[cid]) / 255.0
            name = id2label.get(cid, f"cls_{cid}")
            # 颜色方块
            ax2.add_patch(plt.Rectangle((0.05, y-0.02), 0.04, 0.035, color=col, transform=ax2.transAxes, clip_on=False))
            # 文本
            ax2.text(0.10, y, f"{cid:3d}  {name}", transform=ax2.transAxes, va="center", fontsize=10)

        plt.tight_layout()
        save_path = "segmentation_vis_labeled.png"
        plt.savefig(save_path, dpi=150)
        plt.close()
        print("Saved:", save_path)
        '''

        # 用 150 类做 segmentation
        args.num_classes = 150
        args.id2label = {i: df.loc[df["Idx"] == i+1, "Name"].values[0] for i in range(150)}
        args.label2id = {name: i for i, name in args.id2label.items()}

        image_processor = AutoImageProcessor.from_pretrained('nvidia/mit-b0', do_reduce_labels=True)
        args.image_processor = image_processor
        jitter = ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.1)

        def handle_grayscale_image(image):
            np_image = np.array(image)
            if np_image.ndim == 2:
                tiled_image = np.tile(np.expand_dims(np_image, -1), 3)
                return Image.fromarray(tiled_image)
            else:
                return Image.fromarray(np_image)

        def _prep_mask(x): return np.array(x, np.uint8)

        def train_transforms(b):
            imgs = [handle_grayscale_image(x) for x in b["image"]]
            segs = [_prep_mask(x) for x in b["annotation"]]         # 这里仍是 1..150 (raw)
            out = image_processor(images=imgs, segmentation_maps=segs, return_tensors="pt")
            # out['scene_category'] = b['scene_category']
            '''
            id2label = {0: 'wall', 1: 'building;edifice', 2: 'sky', 3: 'floor;flooring', 4: 'tree', 5: 'ceiling', 6: 'road;route', 7: 'bed', 8: 'windowpane;window', 9: 'grass', 10: 'cabinet', 11: 'sidewalk;pavement', 12: 'person;individual;someone;somebody;mortal;soul', 13: 'earth;ground', 14: 'door;double;door', 15: 'table', 16: 'mountain;mount', 17: 'plant;flora;plant;life', 18: 'curtain;drape;drapery;mantle;pall', 19: 'chair', 20: 'car;auto;automobile;machine;motorcar', 21: 'water', 22: 'painting;picture', 23: 'sofa;couch;lounge', 24: 'shelf', 25: 'house', 26: 'sea', 27: 'mirror', 28: 'rug;carpet;carpeting', 29: 'field', 30: 'armchair', 31: 'seat', 32: 'fence;fencing', 33: 'desk', 34: 'rock;stone', 35: 'wardrobe;closet;press', 36: 'lamp', 37: 'bathtub;bathing;tub;bath;tub', 38: 'railing;rail', 39: 'cushion', 40: 'base;pedestal;stand', 41: 'box', 42: 'column;pillar', 43: 'signboard;sign', 44: 'chest;of;drawers;chest;bureau;dresser', 45: 'counter', 46: 'sand', 47: 'sink', 48: 'skyscraper', 49: 'fireplace;hearth;open;fireplace', 50: 'refrigerator;icebox', 51: 'grandstand;covered;stand', 52: 'path', 53: 'stairs;steps', 54: 'runway', 55: 'case;display;case;showcase;vitrine', 56: 'pool;table;billiard;table;snooker;table', 57: 'pillow', 58: 'screen;door;screen', 59: 'stairway;staircase', 60: 'river', 61: 'bridge;span', 62: 'bookcase', 63: 'blind;screen', 64: 'coffee;table;cocktail;table', 65: 'toilet;can;commode;crapper;pot;potty;stool;throne', 66: 'flower', 67: 'book', 68: 'hill', 69: 'bench', 70: 'countertop', 71: 'stove;kitchen;stove;range;kitchen;range;cooking;stove', 72: 'palm;palm;tree', 73: 'kitchen;island', 74: 'computer;computing;machine;computing;device;data;processor;electronic;computer;information;processing;system', 75: 'swivel;chair', 76: 'boat', 77: 'bar', 78: 'arcade;machine', 79: 'hovel;hut;hutch;shack;shanty', 80: 'bus;autobus;coach;charabanc;double-decker;jitney;motorbus;motorcoach;omnibus;passenger;vehicle', 81: 'towel', 82: 'light;light;source', 83: 'truck;motortruck', 84: 'tower', 85: 'chandelier;pendant;pendent', 86: 'awning;sunshade;sunblind', 87: 'streetlight;street;lamp', 88: 'booth;cubicle;stall;kiosk', 89: 'television;television;receiver;television;set;tv;tv;set;idiot;box;boob;tube;telly;goggle;box', 90: 'airplane;aeroplane;plane', 91: 'dirt;track', 92: 'apparel;wearing;apparel;dress;clothes', 93: 'pole', 94: 'land;ground;soil', 95: 'bannister;banister;balustrade;balusters;handrail', 96: 'escalator;moving;staircase;moving;stairway', 97: 'ottoman;pouf;pouffe;puff;hassock', 98: 'bottle', 99: 'buffet;counter;sideboard', 100: 'poster;posting;placard;notice;bill;card', 101: 'stage', 102: 'van', 103: 'ship', 104: 'fountain', 105: 'conveyer;belt;conveyor;belt;conveyer;conveyor;transporter', 106: 'canopy', 107: 'washer;automatic;washer;washing;machine', 108: 'plaything;toy', 109: 'swimming;pool;swimming;bath;natatorium', 110: 'stool', 111: 'barrel;cask', 112: 'basket;handbasket', 113: 'waterfall;falls', 114: 'tent;collapsible;shelter', 115: 'bag', 116: 'minibike;motorbike', 117: 'cradle', 118: 'oven', 119: 'ball', 120: 'food;solid;food', 121: 'step;stair', 122: 'tank;storage;tank', 123: 'trade;name;brand;name;brand;marque', 124: 'microwave;microwave;oven', 125: 'pot;flowerpot', 126: 'animal;animate;being;beast;brute;creature;fauna', 127: 'bicycle;bike;wheel;cycle', 128: 'lake', 129: 'dishwasher;dish;washer;dishwashing;machine', 130: 'screen;silver;screen;projection;screen', 131: 'blanket;cover', 132: 'sculpture', 133: 'hood;exhaust;hood', 134: 'sconce', 135: 'vase', 136: 'traffic;light;traffic;signal;stoplight', 137: 'tray', 138: 'ashcan;trash;can;garbage;can;wastebin;ash;bin;ash-bin;ashbin;dustbin;trash;barrel;trash;bin', 139: 'fan', 140: 'pier;wharf;wharfage;dock', 141: 'crt;screen', 142: 'plate', 143: 'monitor;monitoring;device', 144: 'bulletin;board;notice;board', 145: 'shower', 146: 'radiator', 147: 'glass;drinking;glass', 148: 'clock', 149: 'flag'}

            import os
            import numpy as np
            from PIL import Image, ImageDraw, ImageFont

            os.makedirs("vis_train", exist_ok=True)

            # 取本批第1张
            i = 0
            lab = out["labels"][i].detach().cpu().numpy().astype(np.uint8)  # (H, W), 取值 0..149 或 255
            H, W = lab.shape

            # 为了几何对齐，把“原始图”按标签大小缩放
            base_img = imgs[i].resize((W, H), Image.BILINEAR)
            base_np = np.array(base_img)  # (H, W, 3), uint8

            # 生成彩色 mask（仅为出现的类分配颜色；255 忽略不着色）
            present = [int(c) for c in np.unique(lab) if c != 255]
            color_mask = np.zeros((H, W, 3), dtype=np.uint8)

            # 简单而稳定的配色：按类ID做个哈希
            def _cid2rgb(cid: int):
                r = (37 * cid +  3) % 256
                g = (17 * cid + 29) % 256
                b = (97 * cid + 71) % 256
                return (r, g, b)

            for cid in present:
                color_mask[lab == cid] = _cid2rgb(cid)

            # 叠加
            alpha = 0.5
            overlay = (base_np.astype(np.float32) * (1 - alpha) +
                    color_mask.astype(np.float32) * alpha).astype(np.uint8)

            # 在叠加图上写每个类的标签（取质心）
            over_img = Image.fromarray(overlay)
            draw = ImageDraw.Draw(over_img)
            try:
                font = ImageFont.truetype("DejaVuSans.ttf", 16)
            except:
                font = ImageFont.load_default()

            for cid in present:
                ys, xs = np.where(lab == cid)
                if ys.size == 0: 
                    continue
                cy, cx = int(ys.mean()), int(xs.mean())
                # 只显示主名称（分号前）
                name = str(id2label.get(cid, f"cls_{cid}")).split(";")[0]
                text = f"{cid}: {name}"
                # 简单描边：先画黑后画白
                for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                    draw.text((cx+dx, cy+dy), text, fill=(0,0,0), font=font)
                draw.text((cx, cy), text, fill=(255,255,255), font=font)

            # 拼三联图：原图 | 彩色mask | 叠加
            sep = 8
            canvas = Image.new("RGB", (W*3 + sep*2, H), (255, 255, 255))
            canvas.paste(base_img, (0, 0))
            canvas.paste(Image.fromarray(color_mask), (W + sep, 0))
            canvas.paste(over_img, (W*2 + sep*2, 0))

            # 保存
            save_path = os.path.join("vis_train", f"train.png")
            canvas.save(save_path)
            '''   
            return out

        def test_transforms(b):
            import numpy as np
            import torch

            # 1) 统一为列表
            imgs_in = b["image"]
            anns_in = b.get("annotation", None)
            if not isinstance(imgs_in, list):
                imgs_in = [imgs_in]
            if anns_in is not None and not isinstance(anns_in, list):
                anns_in = [anns_in]

            # 2) 灰度→RGB（不改变几何），标签转 uint8（仍是 RAW: 1..150）
            imgs = [handle_grayscale_image(x) for x in imgs_in]
            segs = None
            if anns_in is not None:
                segs = [np.array(x, dtype=np.uint8) for x in anns_in]      # RAW: 1..150
                segs = [_prep_mask(x) for x in segs]                        # 走你和 train 一样的预处理

            # 3) 先尝试“批处理”调用；如果环境里批处理不兼容，则逐样本处理并手动堆叠
            try:
                if segs is not None:
                    out = image_processor(images=imgs, segmentation_maps=segs, return_tensors="pt")
                else:
                    out = image_processor(images=imgs, return_tensors="pt")
            except Exception:
                # 逐样本处理再堆叠，确保任何情况下都能跑通
                pxs, labs = [], []
                for i in range(len(imgs)):
                    if segs is not None:
                        o = image_processor(images=imgs[i], segmentation_maps=segs[i], return_tensors="pt")
                    else:
                        o = image_processor(images=imgs[i], return_tensors="pt")
                    pxs.append(o["pixel_values"][0])
                    if "labels" in o:
                        labs.append(o["labels"][0])
                out = {"pixel_values": torch.stack(pxs)}
                if labs:
                    out["labels"] = torch.stack(labs)

            # if "scene_category" in b:
            #     out["scene_category"] = b["scene_category"]
            '''
            id2label = {0: 'wall', 1: 'building;edifice', 2: 'sky', 3: 'floor;flooring', 4: 'tree', 5: 'ceiling', 6: 'road;route', 7: 'bed', 8: 'windowpane;window', 9: 'grass', 10: 'cabinet', 11: 'sidewalk;pavement', 12: 'person;individual;someone;somebody;mortal;soul', 13: 'earth;ground', 14: 'door;double;door', 15: 'table', 16: 'mountain;mount', 17: 'plant;flora;plant;life', 18: 'curtain;drape;drapery;mantle;pall', 19: 'chair', 20: 'car;auto;automobile;machine;motorcar', 21: 'water', 22: 'painting;picture', 23: 'sofa;couch;lounge', 24: 'shelf', 25: 'house', 26: 'sea', 27: 'mirror', 28: 'rug;carpet;carpeting', 29: 'field', 30: 'armchair', 31: 'seat', 32: 'fence;fencing', 33: 'desk', 34: 'rock;stone', 35: 'wardrobe;closet;press', 36: 'lamp', 37: 'bathtub;bathing;tub;bath;tub', 38: 'railing;rail', 39: 'cushion', 40: 'base;pedestal;stand', 41: 'box', 42: 'column;pillar', 43: 'signboard;sign', 44: 'chest;of;drawers;chest;bureau;dresser', 45: 'counter', 46: 'sand', 47: 'sink', 48: 'skyscraper', 49: 'fireplace;hearth;open;fireplace', 50: 'refrigerator;icebox', 51: 'grandstand;covered;stand', 52: 'path', 53: 'stairs;steps', 54: 'runway', 55: 'case;display;case;showcase;vitrine', 56: 'pool;table;billiard;table;snooker;table', 57: 'pillow', 58: 'screen;door;screen', 59: 'stairway;staircase', 60: 'river', 61: 'bridge;span', 62: 'bookcase', 63: 'blind;screen', 64: 'coffee;table;cocktail;table', 65: 'toilet;can;commode;crapper;pot;potty;stool;throne', 66: 'flower', 67: 'book', 68: 'hill', 69: 'bench', 70: 'countertop', 71: 'stove;kitchen;stove;range;kitchen;range;cooking;stove', 72: 'palm;palm;tree', 73: 'kitchen;island', 74: 'computer;computing;machine;computing;device;data;processor;electronic;computer;information;processing;system', 75: 'swivel;chair', 76: 'boat', 77: 'bar', 78: 'arcade;machine', 79: 'hovel;hut;hutch;shack;shanty', 80: 'bus;autobus;coach;charabanc;double-decker;jitney;motorbus;motorcoach;omnibus;passenger;vehicle', 81: 'towel', 82: 'light;light;source', 83: 'truck;motortruck', 84: 'tower', 85: 'chandelier;pendant;pendent', 86: 'awning;sunshade;sunblind', 87: 'streetlight;street;lamp', 88: 'booth;cubicle;stall;kiosk', 89: 'television;television;receiver;television;set;tv;tv;set;idiot;box;boob;tube;telly;goggle;box', 90: 'airplane;aeroplane;plane', 91: 'dirt;track', 92: 'apparel;wearing;apparel;dress;clothes', 93: 'pole', 94: 'land;ground;soil', 95: 'bannister;banister;balustrade;balusters;handrail', 96: 'escalator;moving;staircase;moving;stairway', 97: 'ottoman;pouf;pouffe;puff;hassock', 98: 'bottle', 99: 'buffet;counter;sideboard', 100: 'poster;posting;placard;notice;bill;card', 101: 'stage', 102: 'van', 103: 'ship', 104: 'fountain', 105: 'conveyer;belt;conveyor;belt;conveyer;conveyor;transporter', 106: 'canopy', 107: 'washer;automatic;washer;washing;machine', 108: 'plaything;toy', 109: 'swimming;pool;swimming;bath;natatorium', 110: 'stool', 111: 'barrel;cask', 112: 'basket;handbasket', 113: 'waterfall;falls', 114: 'tent;collapsible;shelter', 115: 'bag', 116: 'minibike;motorbike', 117: 'cradle', 118: 'oven', 119: 'ball', 120: 'food;solid;food', 121: 'step;stair', 122: 'tank;storage;tank', 123: 'trade;name;brand;name;brand;marque', 124: 'microwave;microwave;oven', 125: 'pot;flowerpot', 126: 'animal;animate;being;beast;brute;creature;fauna', 127: 'bicycle;bike;wheel;cycle', 128: 'lake', 129: 'dishwasher;dish;washer;dishwashing;machine', 130: 'screen;silver;screen;projection;screen', 131: 'blanket;cover', 132: 'sculpture', 133: 'hood;exhaust;hood', 134: 'sconce', 135: 'vase', 136: 'traffic;light;traffic;signal;stoplight', 137: 'tray', 138: 'ashcan;trash;can;garbage;can;wastebin;ash;bin;ash-bin;ashbin;dustbin;trash;barrel;trash;bin', 139: 'fan', 140: 'pier;wharf;wharfage;dock', 141: 'crt;screen', 142: 'plate', 143: 'monitor;monitoring;device', 144: 'bulletin;board;notice;board', 145: 'shower', 146: 'radiator', 147: 'glass;drinking;glass', 148: 'clock', 149: 'flag'}

            import os
            import numpy as np
            from PIL import Image, ImageDraw, ImageFont

            os.makedirs("vis_train", exist_ok=True)

            # 取本批第1张
            i = 0
            lab = out["labels"][i].detach().cpu().numpy().astype(np.uint8)  # (H, W), 取值 0..149 或 255
            H, W = lab.shape

            # 为了几何对齐，把“原始图”按标签大小缩放
            base_img = imgs[i].resize((W, H), Image.BILINEAR)
            base_np = np.array(base_img)  # (H, W, 3), uint8

            # 生成彩色 mask（仅为出现的类分配颜色；255 忽略不着色）
            present = [int(c) for c in np.unique(lab) if c != 255]
            color_mask = np.zeros((H, W, 3), dtype=np.uint8)

            # 简单而稳定的配色：按类ID做个哈希
            def _cid2rgb(cid: int):
                r = (37 * cid +  3) % 256
                g = (17 * cid + 29) % 256
                b = (97 * cid + 71) % 256
                return (r, g, b)

            for cid in present:
                color_mask[lab == cid] = _cid2rgb(cid)

            # 叠加
            alpha = 0.5
            overlay = (base_np.astype(np.float32) * (1 - alpha) +
                    color_mask.astype(np.float32) * alpha).astype(np.uint8)

            # 在叠加图上写每个类的标签（取质心）
            over_img = Image.fromarray(overlay)
            draw = ImageDraw.Draw(over_img)
            try:
                font = ImageFont.truetype("DejaVuSans.ttf", 16)
            except:
                font = ImageFont.load_default()

            for cid in present:
                ys, xs = np.where(lab == cid)
                if ys.size == 0: 
                    continue
                cy, cx = int(ys.mean()), int(xs.mean())
                # 只显示主名称（分号前）
                name = str(id2label.get(cid, f"cls_{cid}")).split(";")[0]
                text = f"{cid}: {name}"
                # 简单描边：先画黑后画白
                for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                    draw.text((cx+dx, cy+dy), text, fill=(0,0,0), font=font)
                draw.text((cx, cy), text, fill=(255,255,255), font=font)

            # 拼三联图：原图 | 彩色mask | 叠加
            sep = 8
            canvas = Image.new("RGB", (W*3 + sep*2, H), (255, 255, 255))
            canvas.paste(base_img, (0, 0))
            canvas.paste(Image.fromarray(color_mask), (W + sep, 0))
            canvas.paste(over_img, (W*2 + sep*2, 0))

            # 保存
            save_path = os.path.join("vis_train", f"test.png")
            canvas.save(save_path)
            '''   
            
            return out

        if 'depthffm_fim' in args.model_heterogeneity or 'depthffm_hfim' in args.model_heterogeneity or 'depthffm_lgfim' in args.model_heterogeneity:
            if args.model_heterogeneity == 'depthffm_fim_knapsack' or args.model_heterogeneity == 'depthffm_fim_dropping' or args.model_heterogeneity == 'depthffm_fim_indicator' or args.model_heterogeneity == 'depthffm_hfim_knapsack' or args.model_heterogeneity == 'depthffm_lgfim_knapsack':
                # FIM dataset
                dataset_fim = dataset['train'] 
                selected_indices_fim = []
                #############
                ## uniform ##
                #############
                '''
                # Get the unique fine labels and their counts
                labels_count_fim = defaultdict(int)
                for label in dataset_fim['fine_label']:
                    labels_count_fim[label] += 1
                # Determine the number of samples to select from each category (0.2% of the count)
                num_samples_per_category_fim = {label: int(0.002 * count) for label, count in labels_count_fim.items()}
                # Randomly select samples from each category
                for label, count in num_samples_per_category_fim.items():
                    indices_fim = np.where(np.array(dataset_fim['fine_label']) == label)[0]
                    selected_indices_fim.extend(np.random.choice(indices_fim, count, replace=False))
                '''
                #############
                ## random ###
                #############
                selected_indices_fim.extend(np.random.choice(list(range(len(dataset_fim))), 100, replace=False))
                args.logger.info('selected_indices_fim:')
                args.logger.info(selected_indices_fim)
                # Create the subset dataset
                dataset_fim = dataset_fim.select(selected_indices_fim)
                # remove overlap
                dataset['train'] = dataset['train'].select(list(set(range(len(dataset['train']))) - set(selected_indices_fim)))
                
                dataset_fim = dataset_fim.set_transform(test_transforms)

            elif args.model_heterogeneity == 'depthffm_fim_external':
                #############
                ## proxy ####
                #############
                # dataset_fim = load_dataset('TNILab/cifar100_proxydata')
                # dataset_fim = dataset_fim.rename_column('label', 'fine_label')
                # dataset_fim = dataset_fim.rename_column('image', 'img')
                # dataset_fim = dataset_fim['train']

                # dataset_fim = dataset_fim.with_transform(preprocess_proxy)
                raise Exception("Not implemented!")

        dataset["train"].set_transform(train_transforms)
        dataset["validation"].set_transform(test_transforms)

        dataset_train = dataset["train"]
        dataset_test = dataset["validation"]

        pik_path = os.path.join(path,'scene_parse_150_dict_users.pik')
        if os.path.isfile(pik_path):
            with open(pik_path, 'rb') as f: 
                dict_users = dill.load(f) 
        if len(dict_users) < 1:
            if args.iid:
                dict_users = iid(dataset_train, args.num_users)
                if args.freeze_datasplit:
                    with open(pik_path, 'wb') as f: 
                        dill.dump(dict_users, f)
            else:
                if args.noniid_type == 'pathological':
                    least_samples = 10 if args.pat_num_cls > 3 else 16
                    split = ClassWisePartitioner(rng=np.random.RandomState(2),
                                                 n_class_per_share=args.pat_num_cls,
                                                 min_n_sample_per_share=least_samples,
                                                 partition_mode=args.partition_mode,
                                                 verbose=True)
                    _tr_labels = dataset['train']['scene_category']  # labels in the original order
                    args._idx_by_user, _user_ids_by_cls = split(_tr_labels, args.num_users,
                                                        return_user_ids_by_class=True)
                    print(f" train split size: {[len(idxs) for idxs in args._idx_by_user]}")
                    args._tr_labels = np.array(_tr_labels)
                    print(f"    | train classes: "
                        f"{[f'{np.unique(args._tr_labels[idxs]).tolist()}' for idxs in args._idx_by_user]}")
                    dict_users = {index: set(inner_list) for index, inner_list in enumerate(args._idx_by_user)}
                elif args.noniid_type == 'dirichlet':
                    least_samples = 50
                    N = len(dataset['train'])
                    K = args.num_classes
                    dataidx_map = {}
                    min_size = 0
                    assigned_ids = []
                    idx_batch = [[] for _ in range(args.num_users)]

                    if args.partition_mode == 'dir':
                        while min_size < least_samples:
                            for k in range(K):
                                idx_k = np.where(np.array(dataset['train']['scene_category']) == k)[0]
                                np.random.shuffle(idx_k)
                                proportions = np.random.dirichlet(np.repeat(args.dir_cls_alpha, args.num_users))
                                proportions = np.array([p*(len(idx_j)<N/args.num_users) for p,idx_j in zip(proportions,idx_batch)])
                                proportions = proportions/proportions.sum()
                                proportions = (np.cumsum(proportions)*len(idx_k)).astype(int)[:-1]
                                idx_batch = [idx_j + idx.tolist() for idx_j,idx in zip(idx_batch,np.split(idx_k,proportions))]
                                min_size = min([len(idx_j) for idx_j in idx_batch])
                    elif args.partition_mode == 'uni':
                        for i in tqdm(range(args.num_users), total=args.num_users):
                            weights = torch.zeros(N)
                            proportions = np.random.dirichlet(np.repeat(args.dir_cls_alpha, K))
                            for k in range(K):
                                idx_k = np.where(np.array(dataset['train']['scene_category']) == k)[0]
                                weights[idx_k]=proportions[k]
                            weights[assigned_ids] = 0.0
                            idx_batch[i] = (torch.multinomial(weights, int(N/args.num_users), replacement=False)).tolist()
                            assigned_ids+=idx_batch[i]

                    for j in range(args.num_users):
                        np.random.shuffle(idx_batch[j])
                        dataidx_map[j] = idx_batch[j]
                    
                    args._idx_by_user = [dataidx_map[key] for key in dataidx_map]
                    
                    print(f" train split size: {[len(idxs) for idxs in args._idx_by_user]}")
                    args._tr_labels = np.array(dataset['train']['scene_category'])
                    print(f"    | train classes: "
                        f"{[f'{np.unique(args._tr_labels[idxs]).tolist()}' for idxs in args._idx_by_user]}")
                    dict_users = {index: set(inner_list) for index, inner_list in enumerate(args._idx_by_user)}

                # dict_users = noniid_arrow(dataset_train, num_users=args.num_users, class_num=args.noniid_num_cls, iid_data_amplify=args.noniid_data_amplify)
                if args.freeze_datasplit:
                    with open(pik_path, 'wb') as f: 
                        dill.dump(dict_users, f)

    elif args.dataset == 'TNILab/pascal_voc_seg_train_val':
        path = './data/dataset/pascal_voc_seg_train_val'
        dataset = load_dataset("TNILab/pascal_voc_seg_train_val", keep_in_memory=True)
        args.labels = dataset['train'].features["scene_category"].names
        
        # Pascal VOC 20 类（前景）
        VOC20 = [
            "aeroplane","bicycle","bird","boat","bottle",
            "bus","car","cat","chair","cow",
            "diningtable","dog","horse","motorbike","person",
            "pottedplant","sheep","sofa","train","tvmonitor",
        ]
        # 用 20 类做 segmentation
        args.num_classes = 20
        args.id2label = {0: "background", **{i+1: name for i, name in enumerate(VOC20)}}
        args.label2id = {name: idx for idx, name in args.id2label.items()}
        '''
        import numpy as np
        import matplotlib.pyplot as plt
        import matplotlib.patheffects as pe
        from PIL import Image
        import pandas as pd, io, requests, re

        # ==== 读取第 2 张 ====
        ex = dataset["train"][2]
        img = np.array(ex["image"])                   # H,W,3
        mask = np.array(ex["annotation"], np.uint8)   # H,W

        IGNORE_INDEX = 255

        # ==== 这张图里出现了哪些类 ====
        uniq = np.unique(mask)
        present = [int(c) for c in uniq if c != IGNORE_INDEX]
        present.sort()

        # ==== 给每个类分配颜色（固定调色板） ====
        # 可替换为 ADE20K 官方调色板，这里用 matplotlib tab20 演示
        cmap = plt.cm.get_cmap("tab20", 20)
        id2color = {}
        for i, cid in enumerate(present):
            col = (np.array(cmap(i % 20)[:3]) * 255).astype(np.uint8)
            id2color[cid] = tuple(col.tolist())

        # ==== 生成彩色 mask 与叠加图 ====
        color_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
        for cid, col in id2color.items():
            color_mask[mask == cid] = col

        alpha = 0.5
        overlay = (img * (1 - alpha) + color_mask * alpha).astype(np.uint8)

        # ==== 在每个类的“质心”位置写文本标签 ====
        def put_label(ax, yx, text):
            y, x = yx
            ax.text(
                x, y, text,
                fontsize=10, weight="bold", color="white", ha="center", va="center",
                path_effects=[pe.withStroke(linewidth=2.5, foreground="black")]
            )

        fig = plt.figure(figsize=(16,6))

        # 左：叠加图并在图上写标签
        ax1 = fig.add_subplot(1,2,1)
        ax1.imshow(overlay)
        ax1.set_title("Overlay with labels")
        ax1.axis("off")

        for cid in present:
            ys, xs = np.where(mask == cid)
            if ys.size == 0: 
                continue
            # 质心（简单平均）。有时候会落在边缘，小偏一点更清晰：
            cy, cx = int(ys.mean()), int(xs.mean())
            name = args.id2label.get(cid, f"cls_{cid}")
            put_label(ax1, (cy, cx), name.split(";")[0])  # 只取主名；想显示全名可去掉 split

        # 右：图例（颜色 + 文本）
        ax2 = fig.add_subplot(1,2,2)
        ax2.axis("off")
        ax2.set_title("Legend (classes present)")
        y0 = 0.98
        dy = 0.045
        for i, cid in enumerate(present[:25]):  # 最多展示 25 个，太多会溢出
            y = y0 - i*dy
            if y < 0.02: break
            col = np.array(id2color[cid]) / 255.0
            name = args.id2label.get(cid, f"cls_{cid}")
            # 颜色方块
            ax2.add_patch(plt.Rectangle((0.05, y-0.02), 0.04, 0.035, color=col, transform=ax2.transAxes, clip_on=False))
            # 文本
            ax2.text(0.10, y, f"{cid:3d}  {name}", transform=ax2.transAxes, va="center", fontsize=10)

        plt.tight_layout()
        save_path = "segmentation_vis_labeled.png"
        plt.savefig(save_path, dpi=150)
        plt.close()
        print("Saved:", save_path)
        '''

        image_processor = AutoImageProcessor.from_pretrained('nvidia/mit-b0', do_reduce_labels=True)
        args.image_processor = image_processor
        jitter = ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.1)

        def handle_grayscale_image(image):
            np_image = np.array(image)
            if np_image.ndim == 2:
                tiled_image = np.tile(np.expand_dims(np_image, -1), 3)
                return Image.fromarray(tiled_image)
            else:
                return Image.fromarray(np_image)

        def _prep_mask(x): return np.array(x, np.uint8)

        def train_transforms(b):
            imgs = [handle_grayscale_image(x) for x in b["image"]]
            segs = [_prep_mask(x) for x in b["annotation"]]         # 这里仍是 1..150 (raw)
            out = image_processor(images=imgs, segmentation_maps=segs, return_tensors="pt")
            # out['scene_category'] = b['scene_category']
            '''
            id2label = {0: 'wall', 1: 'building;edifice', 2: 'sky', 3: 'floor;flooring', 4: 'tree', 5: 'ceiling', 6: 'road;route', 7: 'bed', 8: 'windowpane;window', 9: 'grass', 10: 'cabinet', 11: 'sidewalk;pavement', 12: 'person;individual;someone;somebody;mortal;soul', 13: 'earth;ground', 14: 'door;double;door', 15: 'table', 16: 'mountain;mount', 17: 'plant;flora;plant;life', 18: 'curtain;drape;drapery;mantle;pall', 19: 'chair', 20: 'car;auto;automobile;machine;motorcar', 21: 'water', 22: 'painting;picture', 23: 'sofa;couch;lounge', 24: 'shelf', 25: 'house', 26: 'sea', 27: 'mirror', 28: 'rug;carpet;carpeting', 29: 'field', 30: 'armchair', 31: 'seat', 32: 'fence;fencing', 33: 'desk', 34: 'rock;stone', 35: 'wardrobe;closet;press', 36: 'lamp', 37: 'bathtub;bathing;tub;bath;tub', 38: 'railing;rail', 39: 'cushion', 40: 'base;pedestal;stand', 41: 'box', 42: 'column;pillar', 43: 'signboard;sign', 44: 'chest;of;drawers;chest;bureau;dresser', 45: 'counter', 46: 'sand', 47: 'sink', 48: 'skyscraper', 49: 'fireplace;hearth;open;fireplace', 50: 'refrigerator;icebox', 51: 'grandstand;covered;stand', 52: 'path', 53: 'stairs;steps', 54: 'runway', 55: 'case;display;case;showcase;vitrine', 56: 'pool;table;billiard;table;snooker;table', 57: 'pillow', 58: 'screen;door;screen', 59: 'stairway;staircase', 60: 'river', 61: 'bridge;span', 62: 'bookcase', 63: 'blind;screen', 64: 'coffee;table;cocktail;table', 65: 'toilet;can;commode;crapper;pot;potty;stool;throne', 66: 'flower', 67: 'book', 68: 'hill', 69: 'bench', 70: 'countertop', 71: 'stove;kitchen;stove;range;kitchen;range;cooking;stove', 72: 'palm;palm;tree', 73: 'kitchen;island', 74: 'computer;computing;machine;computing;device;data;processor;electronic;computer;information;processing;system', 75: 'swivel;chair', 76: 'boat', 77: 'bar', 78: 'arcade;machine', 79: 'hovel;hut;hutch;shack;shanty', 80: 'bus;autobus;coach;charabanc;double-decker;jitney;motorbus;motorcoach;omnibus;passenger;vehicle', 81: 'towel', 82: 'light;light;source', 83: 'truck;motortruck', 84: 'tower', 85: 'chandelier;pendant;pendent', 86: 'awning;sunshade;sunblind', 87: 'streetlight;street;lamp', 88: 'booth;cubicle;stall;kiosk', 89: 'television;television;receiver;television;set;tv;tv;set;idiot;box;boob;tube;telly;goggle;box', 90: 'airplane;aeroplane;plane', 91: 'dirt;track', 92: 'apparel;wearing;apparel;dress;clothes', 93: 'pole', 94: 'land;ground;soil', 95: 'bannister;banister;balustrade;balusters;handrail', 96: 'escalator;moving;staircase;moving;stairway', 97: 'ottoman;pouf;pouffe;puff;hassock', 98: 'bottle', 99: 'buffet;counter;sideboard', 100: 'poster;posting;placard;notice;bill;card', 101: 'stage', 102: 'van', 103: 'ship', 104: 'fountain', 105: 'conveyer;belt;conveyor;belt;conveyer;conveyor;transporter', 106: 'canopy', 107: 'washer;automatic;washer;washing;machine', 108: 'plaything;toy', 109: 'swimming;pool;swimming;bath;natatorium', 110: 'stool', 111: 'barrel;cask', 112: 'basket;handbasket', 113: 'waterfall;falls', 114: 'tent;collapsible;shelter', 115: 'bag', 116: 'minibike;motorbike', 117: 'cradle', 118: 'oven', 119: 'ball', 120: 'food;solid;food', 121: 'step;stair', 122: 'tank;storage;tank', 123: 'trade;name;brand;name;brand;marque', 124: 'microwave;microwave;oven', 125: 'pot;flowerpot', 126: 'animal;animate;being;beast;brute;creature;fauna', 127: 'bicycle;bike;wheel;cycle', 128: 'lake', 129: 'dishwasher;dish;washer;dishwashing;machine', 130: 'screen;silver;screen;projection;screen', 131: 'blanket;cover', 132: 'sculpture', 133: 'hood;exhaust;hood', 134: 'sconce', 135: 'vase', 136: 'traffic;light;traffic;signal;stoplight', 137: 'tray', 138: 'ashcan;trash;can;garbage;can;wastebin;ash;bin;ash-bin;ashbin;dustbin;trash;barrel;trash;bin', 139: 'fan', 140: 'pier;wharf;wharfage;dock', 141: 'crt;screen', 142: 'plate', 143: 'monitor;monitoring;device', 144: 'bulletin;board;notice;board', 145: 'shower', 146: 'radiator', 147: 'glass;drinking;glass', 148: 'clock', 149: 'flag'}

            import os
            import numpy as np
            from PIL import Image, ImageDraw, ImageFont

            os.makedirs("vis_train", exist_ok=True)

            # 取本批第1张
            i = 0
            lab = out["labels"][i].detach().cpu().numpy().astype(np.uint8)  # (H, W), 取值 0..149 或 255
            H, W = lab.shape

            # 为了几何对齐，把“原始图”按标签大小缩放
            base_img = imgs[i].resize((W, H), Image.BILINEAR)
            base_np = np.array(base_img)  # (H, W, 3), uint8

            # 生成彩色 mask（仅为出现的类分配颜色；255 忽略不着色）
            present = [int(c) for c in np.unique(lab) if c != 255]
            color_mask = np.zeros((H, W, 3), dtype=np.uint8)

            # 简单而稳定的配色：按类ID做个哈希
            def _cid2rgb(cid: int):
                r = (37 * cid +  3) % 256
                g = (17 * cid + 29) % 256
                b = (97 * cid + 71) % 256
                return (r, g, b)

            for cid in present:
                color_mask[lab == cid] = _cid2rgb(cid)

            # 叠加
            alpha = 0.5
            overlay = (base_np.astype(np.float32) * (1 - alpha) +
                    color_mask.astype(np.float32) * alpha).astype(np.uint8)

            # 在叠加图上写每个类的标签（取质心）
            over_img = Image.fromarray(overlay)
            draw = ImageDraw.Draw(over_img)
            try:
                font = ImageFont.truetype("DejaVuSans.ttf", 16)
            except:
                font = ImageFont.load_default()

            for cid in present:
                ys, xs = np.where(lab == cid)
                if ys.size == 0: 
                    continue
                cy, cx = int(ys.mean()), int(xs.mean())
                # 只显示主名称（分号前）
                name = str(id2label.get(cid, f"cls_{cid}")).split(";")[0]
                text = f"{cid}: {name}"
                # 简单描边：先画黑后画白
                for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                    draw.text((cx+dx, cy+dy), text, fill=(0,0,0), font=font)
                draw.text((cx, cy), text, fill=(255,255,255), font=font)

            # 拼三联图：原图 | 彩色mask | 叠加
            sep = 8
            canvas = Image.new("RGB", (W*3 + sep*2, H), (255, 255, 255))
            canvas.paste(base_img, (0, 0))
            canvas.paste(Image.fromarray(color_mask), (W + sep, 0))
            canvas.paste(over_img, (W*2 + sep*2, 0))

            # 保存
            save_path = os.path.join("vis_train", f"train.png")
            canvas.save(save_path)
            '''   
            return out

        def test_transforms(b):
            import numpy as np
            import torch

            # 1) 统一为列表
            imgs_in = b["image"]
            anns_in = b.get("annotation", None)
            if not isinstance(imgs_in, list):
                imgs_in = [imgs_in]
            if anns_in is not None and not isinstance(anns_in, list):
                anns_in = [anns_in]

            # 2) 灰度→RGB（不改变几何），标签转 uint8（仍是 RAW: 1..150）
            imgs = [handle_grayscale_image(x) for x in imgs_in]
            segs = None
            if anns_in is not None:
                segs = [np.array(x, dtype=np.uint8) for x in anns_in]      # RAW: 1..150
                segs = [_prep_mask(x) for x in segs]                        # 走你和 train 一样的预处理

            # 3) 先尝试“批处理”调用；如果环境里批处理不兼容，则逐样本处理并手动堆叠
            try:
                if segs is not None:
                    out = image_processor(images=imgs, segmentation_maps=segs, return_tensors="pt")
                else:
                    out = image_processor(images=imgs, return_tensors="pt")
            except Exception:
                # 逐样本处理再堆叠，确保任何情况下都能跑通
                pxs, labs = [], []
                for i in range(len(imgs)):
                    if segs is not None:
                        o = image_processor(images=imgs[i], segmentation_maps=segs[i], return_tensors="pt")
                    else:
                        o = image_processor(images=imgs[i], return_tensors="pt")
                    pxs.append(o["pixel_values"][0])
                    if "labels" in o:
                        labs.append(o["labels"][0])
                out = {"pixel_values": torch.stack(pxs)}
                if labs:
                    out["labels"] = torch.stack(labs)

            # if "scene_category" in b:
            #     out["scene_category"] = b["scene_category"]
            '''
            id2label = {0: 'wall', 1: 'building;edifice', 2: 'sky', 3: 'floor;flooring', 4: 'tree', 5: 'ceiling', 6: 'road;route', 7: 'bed', 8: 'windowpane;window', 9: 'grass', 10: 'cabinet', 11: 'sidewalk;pavement', 12: 'person;individual;someone;somebody;mortal;soul', 13: 'earth;ground', 14: 'door;double;door', 15: 'table', 16: 'mountain;mount', 17: 'plant;flora;plant;life', 18: 'curtain;drape;drapery;mantle;pall', 19: 'chair', 20: 'car;auto;automobile;machine;motorcar', 21: 'water', 22: 'painting;picture', 23: 'sofa;couch;lounge', 24: 'shelf', 25: 'house', 26: 'sea', 27: 'mirror', 28: 'rug;carpet;carpeting', 29: 'field', 30: 'armchair', 31: 'seat', 32: 'fence;fencing', 33: 'desk', 34: 'rock;stone', 35: 'wardrobe;closet;press', 36: 'lamp', 37: 'bathtub;bathing;tub;bath;tub', 38: 'railing;rail', 39: 'cushion', 40: 'base;pedestal;stand', 41: 'box', 42: 'column;pillar', 43: 'signboard;sign', 44: 'chest;of;drawers;chest;bureau;dresser', 45: 'counter', 46: 'sand', 47: 'sink', 48: 'skyscraper', 49: 'fireplace;hearth;open;fireplace', 50: 'refrigerator;icebox', 51: 'grandstand;covered;stand', 52: 'path', 53: 'stairs;steps', 54: 'runway', 55: 'case;display;case;showcase;vitrine', 56: 'pool;table;billiard;table;snooker;table', 57: 'pillow', 58: 'screen;door;screen', 59: 'stairway;staircase', 60: 'river', 61: 'bridge;span', 62: 'bookcase', 63: 'blind;screen', 64: 'coffee;table;cocktail;table', 65: 'toilet;can;commode;crapper;pot;potty;stool;throne', 66: 'flower', 67: 'book', 68: 'hill', 69: 'bench', 70: 'countertop', 71: 'stove;kitchen;stove;range;kitchen;range;cooking;stove', 72: 'palm;palm;tree', 73: 'kitchen;island', 74: 'computer;computing;machine;computing;device;data;processor;electronic;computer;information;processing;system', 75: 'swivel;chair', 76: 'boat', 77: 'bar', 78: 'arcade;machine', 79: 'hovel;hut;hutch;shack;shanty', 80: 'bus;autobus;coach;charabanc;double-decker;jitney;motorbus;motorcoach;omnibus;passenger;vehicle', 81: 'towel', 82: 'light;light;source', 83: 'truck;motortruck', 84: 'tower', 85: 'chandelier;pendant;pendent', 86: 'awning;sunshade;sunblind', 87: 'streetlight;street;lamp', 88: 'booth;cubicle;stall;kiosk', 89: 'television;television;receiver;television;set;tv;tv;set;idiot;box;boob;tube;telly;goggle;box', 90: 'airplane;aeroplane;plane', 91: 'dirt;track', 92: 'apparel;wearing;apparel;dress;clothes', 93: 'pole', 94: 'land;ground;soil', 95: 'bannister;banister;balustrade;balusters;handrail', 96: 'escalator;moving;staircase;moving;stairway', 97: 'ottoman;pouf;pouffe;puff;hassock', 98: 'bottle', 99: 'buffet;counter;sideboard', 100: 'poster;posting;placard;notice;bill;card', 101: 'stage', 102: 'van', 103: 'ship', 104: 'fountain', 105: 'conveyer;belt;conveyor;belt;conveyer;conveyor;transporter', 106: 'canopy', 107: 'washer;automatic;washer;washing;machine', 108: 'plaything;toy', 109: 'swimming;pool;swimming;bath;natatorium', 110: 'stool', 111: 'barrel;cask', 112: 'basket;handbasket', 113: 'waterfall;falls', 114: 'tent;collapsible;shelter', 115: 'bag', 116: 'minibike;motorbike', 117: 'cradle', 118: 'oven', 119: 'ball', 120: 'food;solid;food', 121: 'step;stair', 122: 'tank;storage;tank', 123: 'trade;name;brand;name;brand;marque', 124: 'microwave;microwave;oven', 125: 'pot;flowerpot', 126: 'animal;animate;being;beast;brute;creature;fauna', 127: 'bicycle;bike;wheel;cycle', 128: 'lake', 129: 'dishwasher;dish;washer;dishwashing;machine', 130: 'screen;silver;screen;projection;screen', 131: 'blanket;cover', 132: 'sculpture', 133: 'hood;exhaust;hood', 134: 'sconce', 135: 'vase', 136: 'traffic;light;traffic;signal;stoplight', 137: 'tray', 138: 'ashcan;trash;can;garbage;can;wastebin;ash;bin;ash-bin;ashbin;dustbin;trash;barrel;trash;bin', 139: 'fan', 140: 'pier;wharf;wharfage;dock', 141: 'crt;screen', 142: 'plate', 143: 'monitor;monitoring;device', 144: 'bulletin;board;notice;board', 145: 'shower', 146: 'radiator', 147: 'glass;drinking;glass', 148: 'clock', 149: 'flag'}

            import os
            import numpy as np
            from PIL import Image, ImageDraw, ImageFont

            os.makedirs("vis_train", exist_ok=True)

            # 取本批第1张
            i = 0
            lab = out["labels"][i].detach().cpu().numpy().astype(np.uint8)  # (H, W), 取值 0..149 或 255
            H, W = lab.shape

            # 为了几何对齐，把“原始图”按标签大小缩放
            base_img = imgs[i].resize((W, H), Image.BILINEAR)
            base_np = np.array(base_img)  # (H, W, 3), uint8

            # 生成彩色 mask（仅为出现的类分配颜色；255 忽略不着色）
            present = [int(c) for c in np.unique(lab) if c != 255]
            color_mask = np.zeros((H, W, 3), dtype=np.uint8)

            # 简单而稳定的配色：按类ID做个哈希
            def _cid2rgb(cid: int):
                r = (37 * cid +  3) % 256
                g = (17 * cid + 29) % 256
                b = (97 * cid + 71) % 256
                return (r, g, b)

            for cid in present:
                color_mask[lab == cid] = _cid2rgb(cid)

            # 叠加
            alpha = 0.5
            overlay = (base_np.astype(np.float32) * (1 - alpha) +
                    color_mask.astype(np.float32) * alpha).astype(np.uint8)

            # 在叠加图上写每个类的标签（取质心）
            over_img = Image.fromarray(overlay)
            draw = ImageDraw.Draw(over_img)
            try:
                font = ImageFont.truetype("DejaVuSans.ttf", 16)
            except:
                font = ImageFont.load_default()

            for cid in present:
                ys, xs = np.where(lab == cid)
                if ys.size == 0: 
                    continue
                cy, cx = int(ys.mean()), int(xs.mean())
                # 只显示主名称（分号前）
                name = str(id2label.get(cid, f"cls_{cid}")).split(";")[0]
                text = f"{cid}: {name}"
                # 简单描边：先画黑后画白
                for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                    draw.text((cx+dx, cy+dy), text, fill=(0,0,0), font=font)
                draw.text((cx, cy), text, fill=(255,255,255), font=font)

            # 拼三联图：原图 | 彩色mask | 叠加
            sep = 8
            canvas = Image.new("RGB", (W*3 + sep*2, H), (255, 255, 255))
            canvas.paste(base_img, (0, 0))
            canvas.paste(Image.fromarray(color_mask), (W + sep, 0))
            canvas.paste(over_img, (W*2 + sep*2, 0))

            # 保存
            save_path = os.path.join("vis_train", f"test.png")
            canvas.save(save_path)
            '''   
            
            return out

        if 'depthffm_fim' in args.model_heterogeneity or 'depthffm_hfim' in args.model_heterogeneity or 'depthffm_lgfim' in args.model_heterogeneity:
            if args.model_heterogeneity == 'depthffm_fim_knapsack' or args.model_heterogeneity == 'depthffm_fim_dropping' or args.model_heterogeneity == 'depthffm_fim_indicator' or args.model_heterogeneity == 'depthffm_hfim_knapsack' or args.model_heterogeneity == 'depthffm_lgfim_knapsack':
                # FIM dataset
                dataset_fim = dataset['train'] 
                selected_indices_fim = []
                #############
                ## uniform ##
                #############
                '''
                # Get the unique fine labels and their counts
                labels_count_fim = defaultdict(int)
                for label in dataset_fim['fine_label']:
                    labels_count_fim[label] += 1
                # Determine the number of samples to select from each category (0.2% of the count)
                num_samples_per_category_fim = {label: int(0.002 * count) for label, count in labels_count_fim.items()}
                # Randomly select samples from each category
                for label, count in num_samples_per_category_fim.items():
                    indices_fim = np.where(np.array(dataset_fim['fine_label']) == label)[0]
                    selected_indices_fim.extend(np.random.choice(indices_fim, count, replace=False))
                '''
                #############
                ## random ###
                #############
                selected_indices_fim.extend(np.random.choice(list(range(len(dataset_fim))), 100, replace=False))
                args.logger.info('selected_indices_fim:')
                args.logger.info(selected_indices_fim)
                # Create the subset dataset
                dataset_fim = dataset_fim.select(selected_indices_fim)
                # remove overlap
                dataset['train'] = dataset['train'].select(list(set(range(len(dataset['train']))) - set(selected_indices_fim)))
                
                dataset_fim = dataset_fim.set_transform(test_transforms)

            elif args.model_heterogeneity == 'depthffm_fim_external':
                #############
                ## proxy ####
                #############
                # dataset_fim = load_dataset('TNILab/cifar100_proxydata')
                # dataset_fim = dataset_fim.rename_column('label', 'fine_label')
                # dataset_fim = dataset_fim.rename_column('image', 'img')
                # dataset_fim = dataset_fim['train']

                # dataset_fim = dataset_fim.with_transform(preprocess_proxy)
                raise Exception("Not implemented!")

        _tr_labels = dataset['train']['scene_category']
        label_counts = Counter(_tr_labels)

        dataset["train"].set_transform(train_transforms)
        dataset["validation"].set_transform(test_transforms)

        dataset_train = dataset["train"]
        dataset_test = dataset["validation"]

        pik_path = os.path.join(path,'pascal_voc_seg_train_val_dict_users.pik')
        if os.path.isfile(pik_path):
            with open(pik_path, 'rb') as f: 
                dict_users = dill.load(f) 
        if len(dict_users) < 1:
            if args.iid:
                dict_users = iid(dataset_train, args.num_users)
                if args.freeze_datasplit:
                    with open(pik_path, 'wb') as f: 
                        dill.dump(dict_users, f)
            else:
                if args.noniid_type == 'pathological':
                    least_samples = 1
                    split = ClassWisePartitioner(rng=np.random.RandomState(2),
                                                 n_class_per_share=args.pat_num_cls,
                                                 min_n_sample_per_share=least_samples,
                                                 partition_mode=args.partition_mode,
                                                 verbose=True)
                    # _tr_labels = dataset['train']['scene_category']  # labels in the original order
                    args._idx_by_user, _user_ids_by_cls = split(_tr_labels, args.num_users,
                                                        return_user_ids_by_class=True)
                    print(f" train split size: {[len(idxs) for idxs in args._idx_by_user]}")
                    args._tr_labels = np.array(_tr_labels)
                    print(f"    | train classes: "
                        f"{[f'{np.unique(args._tr_labels[idxs]).tolist()}' for idxs in args._idx_by_user]}")
                    dict_users = {index: set(inner_list) for index, inner_list in enumerate(args._idx_by_user)}
                elif args.noniid_type == 'dirichlet':
                    least_samples = 10
                    N = len(dataset['train'])
                    K = args.num_classes
                    dataidx_map = {}
                    min_size = 0
                    assigned_ids = []
                    idx_batch = [[] for _ in range(args.num_users)]

                    if args.partition_mode == 'dir':
                        while min_size < least_samples:
                            for k in range(K):
                                idx_k = np.where(np.array(_tr_labels) == k)[0]
                                np.random.shuffle(idx_k)
                                proportions = np.random.dirichlet(np.repeat(args.dir_cls_alpha, args.num_users))
                                proportions = np.array([p*(len(idx_j)<N/args.num_users) for p,idx_j in zip(proportions,idx_batch)])
                                proportions = proportions/proportions.sum()
                                proportions = (np.cumsum(proportions)*len(idx_k)).astype(int)[:-1]
                                idx_batch = [idx_j + idx.tolist() for idx_j,idx in zip(idx_batch,np.split(idx_k,proportions))]
                                min_size = min([len(idx_j) for idx_j in idx_batch])
                    elif args.partition_mode == 'uni':
                        for i in tqdm(range(args.num_users), total=args.num_users):
                            weights = torch.zeros(N)
                            proportions = np.random.dirichlet(np.repeat(args.dir_cls_alpha, K))
                            for k in range(K):
                                idx_k = np.where(np.array(_tr_labels) == k)[0]
                                weights[idx_k]=proportions[k]
                            weights[assigned_ids] = 0.0
                            idx_batch[i] = (torch.multinomial(weights, int(N/args.num_users), replacement=False)).tolist()
                            assigned_ids+=idx_batch[i]

                    for j in range(args.num_users):
                        np.random.shuffle(idx_batch[j])
                        dataidx_map[j] = idx_batch[j]
                    
                    args._idx_by_user = [dataidx_map[key] for key in dataidx_map]
                    
                    print(f" train split size: {[len(idxs) for idxs in args._idx_by_user]}")
                    args._tr_labels = np.array(_tr_labels)
                    print(f"    | train classes: "
                        f"{[f'{np.unique(args._tr_labels[idxs]).tolist()}' for idxs in args._idx_by_user]}")
                    dict_users = {index: set(inner_list) for index, inner_list in enumerate(args._idx_by_user)}

                # dict_users = noniid_arrow(dataset_train, num_users=args.num_users, class_num=args.noniid_num_cls, iid_data_amplify=args.noniid_data_amplify)
                if args.freeze_datasplit:
                    with open(pik_path, 'wb') as f: 
                        dill.dump(dict_users, f)

    elif args.dataset == 'TNILab/pascal_voc_det_train_val':
        path = './data/dataset/pascal_voc_det_train_val'
        dataset: DatasetDict = load_dataset("TNILab/pascal_voc_det_train_val", keep_in_memory=True)

        # -------------------------
        # 1) 类别映射（0..19，无背景）
        # -------------------------
        VOC20 = [
            "aeroplane","bicycle","bird","boat","bottle",
            "bus","car","cat","chair","cow",
            "diningtable","dog","horse","motorbike","person",
            "pottedplant","sheep","sofa","train","tvmonitor",
        ]
        args.num_classes = 20
        args.id2label = {i: name for i, name in enumerate(VOC20)}
        args.label2id = {name: i for i, name in enumerate(VOC20)}

        # -------------------------
        # 2) 处理器（YOLOS）
        # -------------------------
        image_processor = AutoImageProcessor.from_pretrained(
            "hustvl/yolos-base",
            do_resize=True,
            do_normalize=True
        )
        args.image_processor = image_processor

        # -------------------------
        # 3) 工具函数：图像&坐标
        # -------------------------
        def handle_grayscale_image(image: Image.Image):
            np_image = np.array(image)
            if np_image.ndim == 2:
                tiled_image = np.tile(np.expand_dims(np_image, -1), 3)
                return Image.fromarray(tiled_image)
            elif np_image.ndim == 3 and np_image.shape[2] == 1:
                tiled_image = np.tile(np_image, (1, 1, 3))
                return Image.fromarray(tiled_image)
            else:
                return Image.fromarray(np_image)

        def _xywh_to_xyxy(box):
            x, y, w, h = box
            return [x, y, x + w, y + h]

        def _xyxy_to_xywh(box):
            # box: [x0,y0,x1,y1] -> [x,y,w,h]
            x0, y0, x1, y1 = box
            return [x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)]

        def _label_to_id(c):
            if isinstance(c, str):
                if c in args.label2id:
                    return args.label2id[c]
                c2 = c.strip().lower()
                return args.label2id.get(c2, -1)
            try:
                return int(c)
            except Exception:
                return -1

        # ------------------------------------------------
        # 4) 提取器：快速 VOC 固定字段版 & 通用兼容版
        # ------------------------------------------------
        def fast_voc_extractor(row):
            """
            预期 row["objects"] 为 dict，含:
            - bbox/bboxes/boxes: List[List[4]]  (VOC 多数是 xywh)
            - category/labels/name: List[str|int]
            返回：boxes_xyxy, class_ids
            """
            objs = row["objects"]
            bxs = objs.get('bbox', objs.get('bboxes', objs.get('boxes')))
            labs = objs.get('category', objs.get('labels', objs.get('name')))
            if bxs is None or labs is None:  # 不满足固定结构
                raise KeyError("fast_voc_extractor missing keys")
            boxes_xyxy, class_ids = [], []
            for b, c in zip(bxs, labs):
                if b is None or len(b) != 4:
                    continue
                b = list(map(float, b))
                b = _xywh_to_xyxy(b)  # 假定 VOC 常见 xywh
                cid = _label_to_id(c)
                if cid >= 0:
                    boxes_xyxy.append(b)
                    class_ids.append(cid)
            return boxes_xyxy, class_ids

        def generic_extractor(row):
            """
            兼容多种字段名/形态：
            - row["objects"] 可为 dict 或 list[dict]
            - 或平铺：bboxes/boxes/bbox + labels/category/categories
            """
            # 优先 objects
            if "objects" in row and row["objects"] is not None:
                objs = row["objects"]
                if isinstance(objs, dict):
                    bxs = objs.get('bbox', objs.get('bboxes', objs.get('boxes')))
                    labs = objs.get('category', objs.get('labels', objs.get('name')))
                    if bxs is not None and labs is not None:
                        boxes_xyxy, class_ids = [], []
                        for b, c in zip(bxs, labs):
                            if b is None or len(b) != 4: 
                                continue
                            b = list(map(float, b))
                            b = _xywh_to_xyxy(b)  # 倾向按 xywh 处理
                            cid = _label_to_id(c)
                            if cid >= 0:
                                boxes_xyxy.append(b); class_ids.append(cid)
                        return boxes_xyxy, class_ids
                else:
                    # list[dict]
                    boxes_xyxy, class_ids = [], []
                    for obj in objs:
                        b = obj.get('bbox', obj.get('box', obj.get('bboxes')))
                        c = obj.get('category', obj.get('label', obj.get('name')))
                        if b is None or c is None or len(b) != 4:
                            continue
                        b = list(map(float, b))
                        b = _xywh_to_xyxy(b)
                        cid = _label_to_id(c)
                        if cid >= 0:
                            boxes_xyxy.append(b); class_ids.append(cid)
                    return boxes_xyxy, class_ids

            # 平铺兜底
            bxs = row.get('bboxes', row.get('boxes', row.get('bbox')))
            labs = row.get('labels', row.get('category', row.get('categories')))
            if bxs is None or labs is None:
                # 再试 annotation/anns/targets
                for key in ['annotation', 'anns', 'targets']:
                    objs = row.get(key)
                    if objs is None:
                        continue
                    if isinstance(objs, dict):
                        bxs = objs.get('bbox', objs.get('bboxes', objs.get('boxes')))
                        labs = objs.get('category', objs.get('labels', objs.get('name')))
                    else:
                        boxes_xyxy, class_ids = [], []
                        for obj in objs:
                            b = obj.get('bbox', obj.get('box', obj.get('bboxes')))
                            c = obj.get('category', obj.get('label', obj.get('name')))
                            if b is None or c is None or len(b) != 4:
                                continue
                            b = list(map(float, b))
                            b = _xywh_to_xyxy(b)
                            cid = _label_to_id(c)
                            if cid >= 0:
                                boxes_xyxy.append(b); class_ids.append(cid)
                        return boxes_xyxy, class_ids

            if bxs is None or labs is None:
                raise KeyError(f"generic_extractor: cannot find boxes/labels in {list(row.keys())}")

            boxes_xyxy, class_ids = [], []
            for b, c in zip(bxs, labs):
                if b is None or len(b) != 4:
                    continue
                b = list(map(float, b))
                # 简单启发判断 xywh
                x, y, a, d = b
                as_xywh = (a > 0 and d > 0) and ((x + a) > x) and ((y + d) > y)
                b = _xywh_to_xyxy(b) if as_xywh else b
                cid = _label_to_id(c)
                if cid >= 0:
                    boxes_xyxy.append(b); class_ids.append(cid)
            return boxes_xyxy, class_ids

        '''

        def make_row_extractor(sample_row: dict):
            def _is_fast_voc_compatible(r: dict) -> bool:
                if "objects" not in r or r["objects"] is None or not isinstance(r["objects"], dict):
                    return False
                objs = r["objects"]
                if not any(k in objs for k in ("bbox", "bboxes", "boxes")): return False
                if not any(k in objs for k in ("category", "labels", "name")): return False
                bxs = objs.get('bbox', objs.get('bboxes', objs.get('boxes')))
                if not isinstance(bxs, (list, tuple)) or len(bxs) == 0: return False
                b0 = bxs[0]
                return isinstance(b0, (list, tuple)) and len(b0) == 4

            try:
                if _is_fast_voc_compatible(sample_row):
                    _ = fast_voc_extractor(sample_row)  # 试跑
                    return fast_voc_extractor
                else:
                    _ = generic_extractor(sample_row)
                    return generic_extractor
            except Exception:
                return generic_extractor

        # 选取提取器（用原始样本，避免 transform 干扰）
        first_row = {k: dataset["train"][k][0] for k in dataset["train"].features}
        row_extractor = make_row_extractor(first_row)

        # ------------------------------------------------
        # 5) batched + 并行：计算每图“主类”供非IID划分
        # ------------------------------------------------
        # import os as _os
        # num_proc = max(1, (_os.cpu_count() or 1) - 1)

        # def compute_major_class_batch(batch):
        #     from collections import Counter as _Ctr
        #     def major_for_idx(i):
        #         row = {k: (v[i] if isinstance(v, list) else v) for k, v in batch.items()}
        #         _, cls_ids = row_extractor(row)
        #         if not cls_ids:
        #             return -1
        #         return _Ctr(cls_ids).most_common(1)[0][0]
        #     n = len(batch[next(iter(batch.keys()))])
        #     return {"major_class": [major_for_idx(i) for i in range(n)]}
        
        def compute_major_class_batch(batch):
            from collections import Counter as _Ctr

            def major_for_idx(i):
                row = {k: (v[i] if isinstance(v, list) else v) for k, v in batch.items()}
                boxes, cls_ids = row_extractor(row)
                if not cls_ids or not boxes:
                    return -1
                # 计算每个 bbox 的面积
                areas = [(box[2] - box[0]) * (box[3] - box[1]) for box in boxes]
                # 找到面积最大的 bbox 对应的类别
                max_area_idx = areas.index(max(areas))
                return cls_ids[max_area_idx]

            n = len(batch[next(iter(batch.keys()))])
            return {"major_class": [major_for_idx(i) for i in range(n)]}

        # dataset = DatasetDict({
        #     split: ds.map(
        #         compute_major_class_batch,
        #         batched=True,
        #         num_proc=num_proc,
        #         desc=f"Computing major_class for {split}"
        #     )
        #     for split, ds in dataset.items()
        # })

        dataset.push_to_hub("TNILab/pascal_voc2012_det_train_val")
        '''

        _tr_labels = dataset["train"]["major_class"]

        args.logger.info(f"Major-class distribution (train): {Counter([x for x in _tr_labels if x >= 0])}")

        # ------------------------------------------------
        # 6) 训练/验证 transforms（统一使用选定提取器）
        # ------------------------------------------------
        def _extract_objects_from_row(row):
            """
            输入: row (dict)，至少包含 "objects" (dict 或 list[dict]) 或者平铺列
            输出: boxes_xyxy (List[List[float]]), class_ids (List[int])
            """
            # VOC 格式常见: row["objects"] 是 dict
            if "objects" in row and row["objects"] is not None:
                objs = row["objects"]
                boxes_xyxy, class_ids = [], []
                if isinstance(objs, dict):
                    bxs = objs.get("bbox", objs.get("bboxes", objs.get("boxes")))
                    labs = objs.get("category", objs.get("labels", objs.get("name")))
                    if bxs is None or labs is None:
                        return [], []
                    for b, c in zip(bxs, labs):
                        if b is None or len(b) != 4:
                            continue
                        x, y, w, h = list(map(float, b))  # VOC 默认 xywh
                        boxes_xyxy.append([x, y, x + w, y + h])
                        # 转 label -> id
                        cid = args.label2id.get(c, args.label2id.get(c.strip().lower(), -1)) if isinstance(c, str) else int(c)
                        if cid >= 0:
                            class_ids.append(cid)
                else:
                    # list[dict] 形式
                    boxes_xyxy, class_ids = [], []
                    for obj in objs:
                        b = obj.get("bbox", obj.get("bboxes", obj.get("box")))
                        c = obj.get("category", obj.get("label", obj.get("name")))
                        if b is None or c is None or len(b) != 4:
                            continue
                        x, y, w, h = list(map(float, b))
                        boxes_xyxy.append([x, y, x + w, y + h])
                        cid = args.label2id.get(c, args.label2id.get(c.strip().lower(), -1)) if isinstance(c, str) else int(c)
                        if cid >= 0:
                            class_ids.append(cid)
                return boxes_xyxy, class_ids

            # 平铺列兜底
            bxs = row.get("bboxes", row.get("boxes", row.get("bbox")))
            labs = row.get("labels", row.get("category", row.get("categories")))
            if bxs is None or labs is None:
                return [], []

            boxes_xyxy, class_ids = [], []
            for b, c in zip(bxs, labs):
                if b is None or len(b) != 4:
                    continue
                x, y, w, h = list(map(float, b))
                boxes_xyxy.append([x, y, x + w, y + h])
                cid = args.label2id.get(c, args.label2id.get(c.strip().lower(), -1)) if isinstance(c, str) else int(c)
                if cid >= 0:
                    class_ids.append(cid)

            return boxes_xyxy, class_ids

        def train_transforms(batch):
            # 1) 准备图像列表
            imgs_in = batch["image"]
            if not isinstance(imgs_in, list):
                imgs_in = [imgs_in]

            images = []
            coco_anns = []  # 符合 YOLOS ImageProcessor 的 COCO 批注格式
            for i, img in enumerate(imgs_in):
                img = handle_grayscale_image(img)
                images.append(img)

                # 2) 提取本样本标注（xyxy + class_ids）
                row = {k: (v[i] if isinstance(v, list) else v) for k, v in batch.items()}
                boxes_xyxy, class_ids = _extract_objects_from_row(row)

                # 3) 转成 COCO: xywh + category_id + iscrowd
                anns = []
                for b, cid in zip(boxes_xyxy, class_ids):
                    anns.append({
                        "bbox": _xyxy_to_xywh(b),
                        "category_id": int(cid),  # 0..19
                        "iscrowd": 0,
                    })
                coco_anns.append({
                    "image_id": i,         # 批内唯一即可；不需要全局 ID
                    "annotations": anns
                })

            # 4) 交给 YOLOS 的处理器（注意：此处必须用 annotations=... 而不是 labels=...）
            #    处理器会返回 pixel_values 以及已经按 resize/归一化处理过的 labels(list[dict])
            out = image_processor(
                images=images,
                annotations=coco_anns,
                return_tensors="pt"
            )
            return out  # 包含 pixel_values 和 labels（训练直接喂 model 即可）

        def test_transforms(batch):
            imgs_in = batch["image"]
            if not isinstance(imgs_in, list):
                imgs_in = [imgs_in]

            images = []
            has_ann = ("objects" in batch) or ("annotation" in batch) or ("anns" in batch) or ("targets" in batch) \
                    or any(k in batch for k in ['bboxes','boxes','bbox','labels','category','categories'])

            coco_anns = [] if has_ann else None

            for i, img in enumerate(imgs_in):
                img = handle_grayscale_image(img)
                images.append(img)

                if has_ann:
                    row = {k: (v[i] if isinstance(v, list) else v) for k, v in batch.items()}
                    boxes_xyxy, class_ids = _extract_objects_from_row(row)
                    anns = [{
                        "bbox": _xyxy_to_xywh(b),
                        "category_id": int(cid),
                        "iscrowd": 0,
                    } for b, cid in zip(boxes_xyxy, class_ids)]
                    coco_anns.append({"image_id": i, "annotations": anns})

            if has_ann:
                return image_processor(images=images, annotations=coco_anns, return_tensors="pt")
            else:
                return image_processor(images=images, return_tensors="pt")

        def visualize_and_save(dataset, idx=0, save_path=None):
            """
            Visualize a sample from the dataset with bounding boxes and categories, and save the figure.

            Args:
                dataset: The dataset containing the transformed samples.
                idx: The index of the sample to visualize.
                id2label: A dictionary mapping category IDs to category names.
                save_path: Path to save the figure. If None, the figure will not be saved.
            """
            # Retrieve the sample
            import matplotlib.pyplot as plt

            sample = dataset[idx]
            image = sample["pixel_values"].permute(1, 2, 0).numpy()  # Convert to HWC format
            labels = sample["labels"]

            # Create a figure
            fig, ax = plt.subplots(1, 1, figsize=(10, 10))
            ax.imshow(image)
            ax.axis("off")

            # Plot bounding boxes and labels
            for label in labels:
                bbox = label["bbox"]  # [x, y, w, h]
                category_id = label["category_id"]
                category_name = id2label[category_id] if id2label else str(category_id)

                # Convert bbox from [x, y, w, h] to [x_min, y_min, width, height]
                x_min, y_min, width, height = bbox

                # Draw the bounding box
                rect = plt.Rectangle(
                    (x_min, y_min), width, height, linewidth=2, edgecolor="red", facecolor="none"
                )
                ax.add_patch(rect)

                # Add the category label
                ax.text(
                    x_min,
                    y_min - 5,
                    category_name,
                    color="red",
                    fontsize=10,
                    bbox=dict(facecolor="white", alpha=0.5, edgecolor="none"),
                )

            plt.tight_layout()

            plt.savefig(os.path.join(save_path, 'visualization.png'), dpi=300)
            print(f"Figure saved to {os.path.join(save_path, 'visualization.png')}")

            plt.close(fig)  # Close the figure to free memory

        # 应用 transforms（放在 major_class 计算之后）
        dataset["train"]      = dataset["train"].with_transform(train_transforms)
        dataset["validation"] = dataset["validation"].with_transform(test_transforms)
        dataset_train = dataset["train"]
        dataset_test  = dataset["validation"]

        # Visualize a training sample after transforms
        visualize_and_save(dataset_train, idx=0, save_path=args.log_path)

        # ------------------------------------------------
        # 7) FIM 抽样（保持你原逻辑）
        # ------------------------------------------------
        if 'depthffm_fim' in args.model_heterogeneity or 'depthffm_hfim' in args.model_heterogeneity or 'depthffm_lgfim' in args.model_heterogeneity:
            if args.model_heterogeneity in [
                'depthffm_fim_knapsack','depthffm_fim_dropping','depthffm_fim_indicator',
                'depthffm_hfim_knapsack','depthffm_lgfim_knapsack'
            ]:
                dataset_fim = dataset['train']
                selected_indices_fim = []
                selected_indices_fim.extend(np.random.choice(list(range(len(dataset_fim))), 100, replace=False))
                args.logger.info(f'selected_indices_fim: {selected_indices_fim}')

                dataset_fim = dataset_fim.select(selected_indices_fim)
                dataset['train'] = dataset['train'].select(list(set(range(len(dataset['train']))) - set(selected_indices_fim)))
                dataset_fim = dataset_fim.with_transform(test_transforms)

            elif args.model_heterogeneity == 'depthffm_fim_external':
                raise Exception("Not implemented!")

        # ------------------------------------------------
        # 8) 数据划分（IID/非IID），沿用你的实现
        # ------------------------------------------------
        pik_path = os.path.join(path, 'pascal_voc_det_train_val_dict_users.pik')
        dict_users = {}
        if os.path.isfile(pik_path):
            with open(pik_path, 'rb') as f:
                dict_users = dill.load(f)

        if len(dict_users) < 1:
            if args.iid:
                dict_users = iid(dataset_train, args.num_users)
                if args.freeze_datasplit:
                    with open(pik_path, 'wb') as f:
                        dill.dump(dict_users, f)
            else:
                # 这里用 _tr_labels（major_class）作为单标签代理做划分
                if args.noniid_type == 'pathological':
                    least_samples = 1
                    split = ClassWisePartitioner(
                        rng=np.random.RandomState(2),
                        n_class_per_share=args.pat_num_cls,
                        min_n_sample_per_share=least_samples,
                        partition_mode=args.partition_mode,
                        verbose=True
                    )
                    args._idx_by_user, _user_ids_by_cls = split(_tr_labels, args.num_users, return_user_ids_by_class=True)
                    print(f" train split size: {[len(idxs) for idxs in args._idx_by_user]}")
                    args._tr_labels = np.array(_tr_labels)
                    print(f"    | train classes: "
                        f"{[f'{np.unique(args._tr_labels[idxs]).tolist()}' for idxs in args._idx_by_user]}")
                    dict_users = {index: set(inner_list) for index, inner_list in enumerate(args._idx_by_user)}

                elif args.noniid_type == 'dirichlet':
                    least_samples = 10
                    N = len(dataset['train'])
                    K = args.num_classes
                    dataidx_map = {}
                    min_size = 0
                    assigned_ids = []
                    idx_batch = [[] for _ in range(args.num_users)]

                    if args.partition_mode == 'dir':
                        while min_size < least_samples:
                            for k in range(K):
                                idx_k = np.where(np.array(_tr_labels) == k)[0]
                                np.random.shuffle(idx_k)
                                proportions = np.random.dirichlet(np.repeat(args.dir_cls_alpha, args.num_users))
                                proportions = np.array([p*(len(idx_j) < N/args.num_users) for p, idx_j in zip(proportions, idx_batch)])
                                proportions = proportions / proportions.sum()
                                proportions = (np.cumsum(proportions)*len(idx_k)).astype(int)[:-1]
                                idx_batch = [idx_j + idx.tolist() for idx_j, idx in zip(idx_batch, np.split(idx_k, proportions))]
                                min_size = min([len(idx_j) for idx_j in idx_batch])
                    elif args.partition_mode == 'uni':
                        for i in tqdm(range(args.num_users), total=args.num_users):
                            weights = torch.zeros(N)
                            proportions = np.random.dirichlet(np.repeat(args.dir_cls_alpha, K))
                            for k in range(K):
                                idx_k = np.where(np.array(_tr_labels) == k)[0]
                                weights[idx_k] = proportions[k]
                            weights[assigned_ids] = 0.0
                            idx_batch[i] = (torch.multinomial(weights, int(N/args.num_users), replacement=False)).tolist()
                            assigned_ids += idx_batch[i]

                    for j in range(args.num_users):
                        np.random.shuffle(idx_batch[j])
                        dataidx_map[j] = idx_batch[j]

                    args._idx_by_user = [dataidx_map[key] for key in dataidx_map]
                    print(f" train split size: {[len(idxs) for idxs in args._idx_by_user]}")
                    args._tr_labels = np.array(_tr_labels)
                    print(f"    | train classes: "
                        f"{[f'{np.unique(args._tr_labels[idxs]).tolist()}' for idxs in args._idx_by_user]}")
                    dict_users = {index: set(inner_list) for index, inner_list in enumerate(args._idx_by_user)}

                if args.freeze_datasplit:
                    with open(pik_path, 'wb') as f:
                        dill.dump(dict_users, f)

    elif args.dataset == 'ledgar':
        path = './data/dataset/ledgar'
        args.num_classes = 100

        # Load the dataset
        raw_train_datasets = load_dataset('lex_glue', 'ledgar', split="train")
        raw_test_datasets = load_dataset('lex_glue', 'ledgar', split="test")

        if 'depthffm_fim' in args.model_heterogeneity or 'depthffm_hfim' in args.model_heterogeneity or 'depthffm_lgfim' in args.model_heterogeneity:
            if args.model_heterogeneity == 'depthffm_fim_knapsack' or args.model_heterogeneity == 'depthffm_fim_dropping' or args.model_heterogeneity == 'depthffm_fim_indicator' or args.model_heterogeneity == 'depthffm_hfim_knapsack' or args.model_heterogeneity == 'depthffm_lgfim_knapsack':
                # FIM dataset
                dataset_fim = raw_train_datasets # full test dataset, we then use 10% of them which distributed uniformly on each category
                selected_indices_fim = []
                #############
                ## uniform ##
                #############
                '''
                # Get the unique fine labels and their counts
                labels_count_fim = defaultdict(int)
                for label in dataset_fim['label']:
                    labels_count_fim[label] += 1
                # Determine the number of samples to select from each category (0.2% of the count)
                num_samples_per_category_fim = {label: int(0.002 * count) for label, count in labels_count_fim.items()}
                # Randomly select samples from each category
                for label, count in num_samples_per_category_fim.items():
                    indices_fim = np.where(np.array(dataset_fim['label']) == label)[0]
                    selected_indices_fim.extend(np.random.choice(indices_fim, count, replace=False))
                '''
                #############
                ## random ###
                #############
                selected_indices_fim.extend(np.random.choice(list(range(len(dataset_fim))), 50, replace=False))
                args.logger.info('selected_indices_fim:')
                print(selected_indices_fim)
                # Create the subset dataset
                raw_fim_datasets = dataset_fim.select(selected_indices_fim)
                # remove overlap
                raw_train_datasets = raw_train_datasets.select(list(set(range(len(raw_train_datasets))) - set(selected_indices_fim)))
            elif args.model_heterogeneity == 'depthffm_fim_external':
                #############
                ## proxy ####
                #############
                raw_fim_datasets = load_dataset("TNILab/ledgar_proxydata")['train']

        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased",
                                                   do_lower_case=True,
                                                   use_fast=True)

        def tokenize_function(examples):
            # Tokenize the texts
            batch = tokenizer(
                examples["text"],
                padding="max_length",
                max_length=512,
                truncation=True,
            )
            batch["labels"] = [list(range(args.num_classes)).index(label) for label in examples["label"]]

            return batch

        tokenized_train_datasets = raw_train_datasets.map(tokenize_function, batched=True)
        tokenized_test_datasets = raw_test_datasets.map(tokenize_function, batched=True)
        if 'depthffm_fim' in args.model_heterogeneity or 'depthffm_hfim' in args.model_heterogeneity or 'depthffm_lgfim' in args.model_heterogeneity:
            tokenized_fim_datasets = raw_fim_datasets.map(tokenize_function, batched=True)

        args.data_collator = default_data_collator
        tokenized_train_datasets.set_format('torch')
        tokenized_test_datasets.set_format('torch')
        if 'depthffm_fim' in args.model_heterogeneity or 'depthffm_hfim' in args.model_heterogeneity or 'depthffm_lgfim' in args.model_heterogeneity:
            tokenized_fim_datasets.set_format('torch')
        
        dataset_train = tokenized_train_datasets
        dataset_test = tokenized_test_datasets
        if 'depthffm_fim' in args.model_heterogeneity or 'depthffm_hfim' in args.model_heterogeneity or 'depthffm_lgfim' in args.model_heterogeneity:
            dataset_fim = tokenized_fim_datasets
        
        pik_path = os.path.join(path,'ledgar_dict_users.pik')
        if os.path.isfile(pik_path):
            with open(pik_path, 'rb') as f: 
                dict_users = dill.load(f) 
        if len(dict_users) < 1:
            if args.iid:
                dict_users = iid(dataset_train, args.num_users)
                if args.freeze_datasplit:
                    with open(pik_path, 'wb') as f: 
                        dill.dump(dict_users, f)
            else:
                if args.noniid_type == 'pathological':
                    least_samples = 0 if args.pat_num_cls > 3 else 0
                    split = ClassWisePartitioner(rng=np.random.RandomState(2),
                                                n_class_per_share=args.pat_num_cls,
                                                min_n_sample_per_share=least_samples,
                                                partition_mode=args.partition_mode,
                                                verbose=True)
                    _tr_labels = dataset_train['labels']  # labels in the original order
                    args._idx_by_user, _user_ids_by_cls = split(_tr_labels, args.num_users,
                                                        return_user_ids_by_class=True)
                    print(f" train split size: {[len(idxs) for idxs in args._idx_by_user]}")
                    args._tr_labels = np.array(_tr_labels)
                    print(f"    | train classes: "
                        f"{[f'{np.unique(args._tr_labels[idxs]).tolist()}' for idxs in args._idx_by_user]}")
                    dict_users = {index: set(inner_list) for index, inner_list in enumerate(args._idx_by_user)}
                
                elif args.noniid_type == 'dirichlet':
                    least_samples = 50
                    N = len(dataset_train)
                    K = args.num_classes
                    dataidx_map = {}
                    min_size = 0
                    assigned_ids = []
                    idx_batch = [[] for _ in range(args.num_users)]

                    if args.partition_mode == 'dir':
                        while min_size < least_samples:
                            for k in range(K):
                                idx_k = np.where(np.array(dataset_train['labels']) == k)[0]
                                np.random.shuffle(idx_k)
                                proportions = np.random.dirichlet(np.repeat(args.dir_cls_alpha, args.num_users))
                                proportions = np.array([p*(len(idx_j)<N/args.num_users) for p,idx_j in zip(proportions,idx_batch)])
                                proportions = proportions/proportions.sum()
                                proportions = (np.cumsum(proportions)*len(idx_k)).astype(int)[:-1]
                                idx_batch = [idx_j + idx.tolist() for idx_j,idx in zip(idx_batch,np.split(idx_k,proportions))]
                                min_size = min([len(idx_j) for idx_j in idx_batch])
                    elif args.partition_mode == 'uni':
                        for i in tqdm(range(args.num_users), total=args.num_users):
                            weights = torch.zeros(N)
                            proportions = np.random.dirichlet(np.repeat(args.dir_cls_alpha, K))
                            for k in range(K):
                                idx_k = np.where(np.array(dataset_train['labels']) == k)[0]
                                weights[idx_k]=proportions[k]
                            weights[assigned_ids] = 0.0
                            idx_batch[i] = (torch.multinomial(weights, int(N/args.num_users), replacement=False)).tolist()
                            assigned_ids+=idx_batch[i]

                    for j in range(args.num_users):
                        np.random.shuffle(idx_batch[j])
                        dataidx_map[j] = idx_batch[j]
                    
                    args._idx_by_user = [dataidx_map[key] for key in dataidx_map]
                    
                    print(f" train split size: {[len(idxs) for idxs in args._idx_by_user]}")
                    args._tr_labels = np.array(dataset_train['labels'])
                    print(f"    | train classes: "
                        f"{[f'{np.unique(args._tr_labels[idxs]).tolist()}' for idxs in args._idx_by_user]}")
                    dict_users = {index: set(inner_list) for index, inner_list in enumerate(args._idx_by_user)}

                elif args.noniid_type == 'quantity_skew':
                    args._tr_labels = np.array(dataset_train['labels'])
                    N = len(dataset_train)
                    least_samples = 50
                    min_size = 0
                    try_limit = 50
                    try_cnt = 0
                    while min_size < least_samples:
                        partition = (np.random.dirichlet(args.num_users * [args.dir_par_beta]) * N).astype(int)
                        min_size = np.min(partition)
                        try_cnt += 1
                        if try_cnt > try_limit and least_samples > 10:
                            least_samples -= 10
                        assert least_samples >= 0, 'least_samples should be larger than 0'

                    remaining_ids = list(range(N))
                    args._idx_by_user = []
                    # Create IDs based on the partition
                    for i, size in enumerate(partition):
                        # Sample IDs with replacement
                        sampled_ids = np.random.choice(remaining_ids, size=size, replace=False)
                        remaining_ids = list(set(remaining_ids) - set(sampled_ids))
                        args._idx_by_user.append(sampled_ids)
                    
                    print(f" train split size: {[len(idxs) for idxs in args._idx_by_user]}")
                    print(f"    | train classes: "
                        f"{[f'{np.unique(args._tr_labels[idxs]).tolist()}' for idxs in args._idx_by_user]}")
                    dict_users = {index: set(inner_list) for index, inner_list in enumerate(args._idx_by_user)}

                if args.freeze_datasplit:
                    with open(pik_path, 'wb') as f: 
                        dill.dump(dict_users, f)
    
    elif args.dataset == 'natural_instruction':
        path = './data/dataset/natural_instruction'
        # args.num_classes = 100

        # Load the dataset
        raw_train_datasets = load_dataset('TNILab/Natural_Instruction_FL')['train']
        raw_test_datasets = load_dataset('TNILab/Natural_Instruction_FL')['test']
        raw_fim_datasets = load_dataset('TNILab/Natural_Instruction_FL')['train']

        if 'depthffm_fim' in args.model_heterogeneity:
            if args.model_heterogeneity == 'depthffm_fim' or args.model_heterogeneity == 'depthffm_fim_extradata' or args.model_heterogeneity == 'depthffm_fim_extradata-ft':
                # FIM dataset
                dataset_fim = raw_fim_datasets # full test dataset, we then use 10% of them which distributed uniformly on each category
                selected_indices_fim = []
                #############
                ## uniform ##
                #############
                '''
                # Get the unique fine labels and their counts
                labels_count_fim = defaultdict(int)
                for label in dataset_fim['label']:
                    labels_count_fim[label] += 1
                # Determine the number of samples to select from each category (0.2% of the count)
                num_samples_per_category_fim = {label: int(0.002 * count) for label, count in labels_count_fim.items()}
                # Randomly select samples from each category
                for label, count in num_samples_per_category_fim.items():
                    indices_fim = np.where(np.array(dataset_fim['label']) == label)[0]
                    selected_indices_fim.extend(np.random.choice(indices_fim, count, replace=False))
                '''
                #############
                ## random ###
                #############
                if args.heterogeneous_group == [1/3, 1/3, 1/3]:
                    if args.iid:
                        selected_indices_fim.extend(np.random.choice(list(range(len(dataset_fim))), 50, replace=False))
                    else:
                        if args.pat_num_cls == 15:
                            selected_indices_fim.extend(np.random.choice(list(range(len(dataset_fim))), 613, replace=False))
                        elif args.pat_num_cls == 20:
                            selected_indices_fim.extend(np.random.choice(list(range(len(dataset_fim))), 300, replace=False))#?
                        else:
                            selected_indices_fim.extend(np.random.choice(list(range(len(dataset_fim))), 50, replace=False))
                else:
                    if args.iid:
                        selected_indices_fim.extend(np.random.choice(list(range(len(dataset_fim))), 30, replace=False))#?
                    else:
                        if args.pat_num_cls == 15:
                            selected_indices_fim.extend(np.random.choice(list(range(len(dataset_fim))), 100, replace=False))#?
                        elif args.pat_num_cls == 20:
                            selected_indices_fim.extend(np.random.choice(list(range(len(dataset_fim))), 50, replace=False))
                        else:
                            selected_indices_fim.extend(np.random.choice(list(range(len(dataset_fim))), 50, replace=False))

                args.logger.info('selected_indices_fim:')
                print(selected_indices_fim)
                # Create the subset dataset
                raw_fim_datasets = dataset_fim.select(selected_indices_fim)
                # remove overlap
                raw_train_datasets = raw_train_datasets.select(list(set(range(len(raw_train_datasets))) - set(selected_indices_fim)))
            elif args.model_heterogeneity == 'depthffm_fim_external':
                #############
                ## proxy ####
                #############
                raw_fim_datasets = load_dataset("TNILab/Natural_Instruction_proxydata")['train']

        # tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased",
        #                                            do_lower_case=True,
        #                                            use_fast=True)
        # tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-multilingual-cased")
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        tokenizer.pad_token_id = (0)
        tokenizer.padding_side = "left"
        args.tokenizer = tokenizer
        prompter = Prompter('alpaca')

        # def tokenize_function(examples):
        #     # Tokenize the texts
        #     batch = tokenizer(
        #         examples["text"],
        #         padding="max_length",
        #         max_length=512,
        #         truncation=True,
        #     )
        #     batch["labels"] = [list(range(args.num_classes)).index(label) for label in examples["label"]]

        #     return batch

        def tokenize(tokenizer, prompt, cutoff_len, add_eos_token=True):
            result = tokenizer(
                prompt,
                padding=False,
                # padding="max_length",
                truncation=True,
                max_length=cutoff_len,
                return_tensors=None,
            )
            # if (
            #         result["input_ids"][-1] != tokenizer.sep_token_id
            #         and len(result["input_ids"]) < cutoff_len
            #         and add_eos_token
            # ):
            #     result["input_ids"].append(tokenizer.sep_token_id)
            #     result["attention_mask"].append(1)
            result["labels"] = result["input_ids"].copy()

            return result

        def generate_and_tokenize_prompt(data_point, train_on_inputs):
            full_prompt = prompter.generate_prompt(
                data_point["instruction"],
                data_point["input"],
                data_point["output"],
            )
            tokenized_full_prompt = tokenize(tokenizer, full_prompt, cutoff_len=512, add_eos_token=True)
            if not train_on_inputs:
                user_prompt = prompter.generate_prompt(
                    data_point["instruction"], data_point["input"]
                )
                tokenized_user_prompt = tokenize(tokenizer, user_prompt, cutoff_len=512, add_eos_token=False)
                user_prompt_len = len(tokenized_user_prompt["input_ids"])
                tokenized_full_prompt["labels"] = [
                                                    -100
                                                ] * user_prompt_len + tokenized_full_prompt["labels"][
                                                                        user_prompt_len:
                                                                        ]
            return tokenized_full_prompt

        # tokenized_train_datasets = raw_train_datasets.map(generate_and_tokenize_prompt, train_on_inputs=True)
        tokenized_train_datasets = raw_train_datasets.map(lambda example: generate_and_tokenize_prompt(example, train_on_inputs=True))
        tokenized_test_datasets = raw_test_datasets.map(lambda example: generate_and_tokenize_prompt(example, train_on_inputs=True))
        # tokenized_test_datasets = raw_test_datasets.map(generate_and_tokenize_prompt, train_on_inputs=False)
        if 'depthffm_fim' in args.model_heterogeneity:
            tokenized_fim_datasets = raw_fim_datasets.map(lambda example: generate_and_tokenize_prompt(example, train_on_inputs=True))

        # args.data_collator = default_data_collator
        tokenized_train_datasets.set_format('torch')
        tokenized_test_datasets.set_format('torch')
        if 'depthffm_fim' in args.model_heterogeneity:
            tokenized_fim_datasets.set_format('torch')
        
        dataset_train = tokenized_train_datasets
        dataset_test = tokenized_test_datasets
        if 'depthffm_fim' in args.model_heterogeneity:
            dataset_fim = tokenized_fim_datasets
        
        pik_path = os.path.join(path,'natural_instruction_dict_users.pik')
        if os.path.isfile(pik_path):
            with open(pik_path, 'rb') as f: 
                dict_users = dill.load(f) 
        if len(dict_users) < 1:
            if args.iid:
                dict_users = iid(dataset_train, args.num_users)
                if args.freeze_datasplit:
                    with open(pik_path, 'wb') as f:
                        dill.dump(dict_users, f)
            else:
                if args.noniid_type == 'pathological':
                    least_samples = 0 if args.pat_num_cls > 3 else 0
                    split = ClassWisePartitioner(rng=np.random.RandomState(2),
                                                n_class_per_share=args.pat_num_cls,
                                                min_n_sample_per_share=least_samples,
                                                partition_mode=args.partition_mode,
                                                verbose=True)
                    # _tr_labels = dataset_train['category']  # labels in the original order
                    unique_categories = {category: idx for idx, category in enumerate(set(dataset_train['category']))}
                    _tr_labels = [unique_categories[category] for category in dataset_train['category']]
                    args._idx_by_user, _user_ids_by_cls = split(_tr_labels, args.num_users,
                                                        return_user_ids_by_class=True)
                    print(f" train split size: {[len(idxs) for idxs in args._idx_by_user]}")
                    args._tr_labels = np.array(_tr_labels)
                    print(f"    | train classes: "
                        f"{[f'{np.unique(args._tr_labels[idxs]).tolist()}' for idxs in args._idx_by_user]}")
                    dict_users = {index: set(inner_list) for index, inner_list in enumerate(args._idx_by_user)}

                elif args.noniid_type == 'dirichlet':
                    least_samples = 50
                    N = len(dataset_train)
                    K = args.num_classes
                    dataidx_map = {}
                    min_size = 0
                    assigned_ids = []
                    idx_batch = [[] for _ in range(args.num_users)]

                    if args.partition_mode == 'dir':
                        while min_size < least_samples:
                            for k in range(K):
                                idx_k = np.where(np.array(dataset_train['category']) == k)[0]
                                np.random.shuffle(idx_k)
                                proportions = np.random.dirichlet(np.repeat(args.dir_cls_alpha, args.num_users))
                                proportions = np.array([p*(len(idx_j)<N/args.num_users) for p,idx_j in zip(proportions,idx_batch)])
                                proportions = proportions/proportions.sum()
                                proportions = (np.cumsum(proportions)*len(idx_k)).astype(int)[:-1]
                                idx_batch = [idx_j + idx.tolist() for idx_j,idx in zip(idx_batch,np.split(idx_k,proportions))]
                                min_size = min([len(idx_j) for idx_j in idx_batch])
                    elif args.partition_mode == 'uni':
                        for i in tqdm(range(args.num_users), total=args.num_users):
                            weights = torch.zeros(N)
                            proportions = np.random.dirichlet(np.repeat(args.dir_cls_alpha, K))
                            for k in range(K):
                                idx_k = np.where(np.array(dataset_train['category']) == k)[0]
                                weights[idx_k]=proportions[k]
                            weights[assigned_ids] = 0.0
                            idx_batch[i] = (torch.multinomial(weights, int(N/args.num_users), replacement=False)).tolist()
                            assigned_ids+=idx_batch[i]

                    for j in range(args.num_users):
                        np.random.shuffle(idx_batch[j])
                        dataidx_map[j] = idx_batch[j]
                    
                    args._idx_by_user = [dataidx_map[key] for key in dataidx_map]
                    
                    print(f" train split size: {[len(idxs) for idxs in args._idx_by_user]}")
                    args._tr_labels = np.array(dataset_train['category'])
                    print(f"    | train classes: "
                        f"{[f'{np.unique(args._tr_labels[idxs]).tolist()}' for idxs in args._idx_by_user]}")
                    dict_users = {index: set(inner_list) for index, inner_list in enumerate(args._idx_by_user)}

                elif args.noniid_type == 'quantity_skew':
                    args._tr_labels = np.array(dataset_train['labels'])
                    N = len(dataset_train)
                    least_samples = 50
                    min_size = 0
                    try_limit = 50
                    try_cnt = 0
                    while min_size < least_samples:
                        partition = (np.random.dirichlet(args.num_users * [args.dir_par_beta]) * N).astype(int)
                        min_size = np.min(partition)
                        try_cnt += 1
                        if try_cnt > try_limit and least_samples > 10:
                            least_samples -= 10
                        assert least_samples >= 0, 'least_samples should be larger than 0'

                    remaining_ids = list(range(N))
                    args._idx_by_user = []
                    # Create IDs based on the partition
                    for i, size in enumerate(partition):
                        # Sample IDs with replacement
                        sampled_ids = np.random.choice(remaining_ids, size=size, replace=False)
                        remaining_ids = list(set(remaining_ids) - set(sampled_ids))
                        args._idx_by_user.append(sampled_ids)
                    
                    print(f" train split size: {[len(idxs) for idxs in args._idx_by_user]}")
                    print(f"    | train classes: "
                        f"{[f'{np.unique(args._tr_labels[idxs]).tolist()}' for idxs in args._idx_by_user]}")
                    dict_users = {index: set(inner_list) for index, inner_list in enumerate(args._idx_by_user)}

                if args.freeze_datasplit:
                    with open(pik_path, 'wb') as f: 
                        dill.dump(dict_users, f)

    elif args.dataset == 'dolly15k':
        path = './data/dataset/dolly15k'
        # args.num_classes = 100

        # Load the dataset
        raw_train_datasets = load_dataset("json", data_files="data/dataset/dolly15k/train_data.json", split="train")
        raw_test_datasets = load_dataset("json", data_files="data/dataset/dolly15k/test_data.json", split="train")

        if 'depthffm_fim' in args.model_heterogeneity:
            if args.model_heterogeneity == 'depthffm_fim' or args.model_heterogeneity == 'depthffm_fim_extradata' or args.model_heterogeneity == 'depthffm_fim_extradata-ft':
                # FIM dataset
                dataset_fim = raw_train_datasets # full test dataset, we then use 10% of them which distributed uniformly on each category
                selected_indices_fim = []
                #############
                ## uniform ##
                #############
                '''
                # Get the unique fine labels and their counts
                labels_count_fim = defaultdict(int)
                for label in dataset_fim['label']:
                    labels_count_fim[label] += 1
                # Determine the number of samples to select from each category (0.2% of the count)
                num_samples_per_category_fim = {label: int(0.002 * count) for label, count in labels_count_fim.items()}
                # Randomly select samples from each category
                for label, count in num_samples_per_category_fim.items():
                    indices_fim = np.where(np.array(dataset_fim['label']) == label)[0]
                    selected_indices_fim.extend(np.random.choice(indices_fim, count, replace=False))
                '''
                #############
                ## random ###
                #############
                if args.heterogeneous_group == [1/3, 1/3, 1/3]:
                    selected_indices_fim.extend(np.random.choice(list(range(len(dataset_fim))), 50, replace=False))
                else:
                    selected_indices_fim.extend(np.random.choice(list(range(len(dataset_fim))), 30, replace=False))

                args.logger.info('selected_indices_fim:')
                print(selected_indices_fim)
                # Create the subset dataset
                raw_fim_datasets = dataset_fim.select(selected_indices_fim)
                # remove overlap
                raw_train_datasets = raw_train_datasets.select(list(set(range(len(raw_train_datasets))) - set(selected_indices_fim)))
            elif args.model_heterogeneity == 'depthffm_fim_external':
                #############
                ## proxy ####
                #############
                raise Exception("Not Support")

        # tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased",
        #                                            do_lower_case=True,
        #                                            use_fast=True)
        # tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-multilingual-cased")
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        tokenizer.pad_token_id = (0)
        tokenizer.padding_side = "left"
        args.tokenizer = tokenizer
        prompter = Prompter('alpaca')

        # def tokenize_function(examples):
        #     # Tokenize the texts
        #     batch = tokenizer(
        #         examples["text"],
        #         padding="max_length",
        #         max_length=512,
        #         truncation=True,
        #     )
        #     batch["labels"] = [list(range(args.num_classes)).index(label) for label in examples["label"]]

        #     return batch

        def tokenize(tokenizer, prompt, cutoff_len, add_eos_token=True):
            result = tokenizer(
                prompt,
                padding=False,
                # padding="max_length",
                truncation=True,
                max_length=cutoff_len,
                return_tensors=None,
            )
            # if (
            #         result["input_ids"][-1] != tokenizer.sep_token_id
            #         and len(result["input_ids"]) < cutoff_len
            #         and add_eos_token
            # ):
            #     result["input_ids"].append(tokenizer.sep_token_id)
            #     result["attention_mask"].append(1)
            result["labels"] = result["input_ids"].copy()

            return result

        def generate_and_tokenize_prompt(data_point, train_on_inputs):
            full_prompt = prompter.generate_prompt(
                data_point["instruction"],
                data_point["context"],
                data_point["response"],
            )
            tokenized_full_prompt = tokenize(tokenizer, full_prompt, cutoff_len=512, add_eos_token=True)
            if not train_on_inputs:
                user_prompt = prompter.generate_prompt(
                    data_point["instruction"], data_point["context"]
                )
                tokenized_user_prompt = tokenize(tokenizer, user_prompt, cutoff_len=512, add_eos_token=False)
                user_prompt_len = len(tokenized_user_prompt["input_ids"])
                tokenized_full_prompt["labels"] = [
                                                    -100
                                                ] * user_prompt_len + tokenized_full_prompt["labels"][
                                                                        user_prompt_len:
                                                                        ]
            return tokenized_full_prompt

        # tokenized_train_datasets = raw_train_datasets.map(generate_and_tokenize_prompt, train_on_inputs=True)
        tokenized_train_datasets = raw_train_datasets.map(lambda example: generate_and_tokenize_prompt(example, train_on_inputs=True))
        tokenized_test_datasets = raw_test_datasets.map(lambda example: generate_and_tokenize_prompt(example, train_on_inputs=True))
        # tokenized_test_datasets = raw_test_datasets.map(generate_and_tokenize_prompt, train_on_inputs=False)
        if 'depthffm_fim' in args.model_heterogeneity:
            tokenized_fim_datasets = raw_fim_datasets.map(lambda example: generate_and_tokenize_prompt(example, train_on_inputs=True))

        # args.data_collator = default_data_collator
        tokenized_train_datasets.set_format('torch')
        tokenized_test_datasets.set_format('torch')
        if 'depthffm_fim' in args.model_heterogeneity:
            tokenized_fim_datasets.set_format('torch')

        dataset_train = tokenized_train_datasets
        dataset_test = tokenized_test_datasets
        if 'depthffm_fim' in args.model_heterogeneity:
            dataset_fim = tokenized_fim_datasets

        pik_path = os.path.join(path,'dolly15k.pik')
        if os.path.isfile(pik_path):
            with open(pik_path, 'rb') as f: 
                dict_users = dill.load(f) 
        if len(dict_users) < 1:
            if args.iid:
                dict_users = iid(dataset_train, args.num_users)
                if args.freeze_datasplit:
                    with open(pik_path, 'wb') as f:
                        dill.dump(dict_users, f)
            else:
                if args.noniid_type == 'pathological':
                    least_samples = 0 if args.pat_num_cls > 3 else 0
                    split = ClassWisePartitioner(rng=np.random.RandomState(2),
                                                n_class_per_share=args.pat_num_cls,
                                                min_n_sample_per_share=least_samples,
                                                partition_mode=args.partition_mode,
                                                verbose=True)
                    # _tr_labels = dataset_train['category']  # labels in the original order
                    unique_categories = {category: idx for idx, category in enumerate(set(dataset_train['category']))}
                    _tr_labels = [unique_categories[category] for category in dataset_train['category']]
                    args._idx_by_user, _user_ids_by_cls = split(_tr_labels, args.num_users,
                                                        return_user_ids_by_class=True)
                    print(f" train split size: {[len(idxs) for idxs in args._idx_by_user]}")
                    args._tr_labels = np.array(_tr_labels)
                    print(f"    | train classes: "
                        f"{[f'{np.unique(args._tr_labels[idxs]).tolist()}' for idxs in args._idx_by_user]}")
                    dict_users = {index: set(inner_list) for index, inner_list in enumerate(args._idx_by_user)}

                elif args.noniid_type == 'dirichlet':
                    least_samples = 50
                    N = len(dataset_train)
                    K = args.num_classes
                    dataidx_map = {}
                    min_size = 0
                    assigned_ids = []
                    idx_batch = [[] for _ in range(args.num_users)]

                    if args.partition_mode == 'dir':
                        while min_size < least_samples:
                            for k in range(K):
                                idx_k = np.where(np.array(dataset_train['category']) == k)[0]
                                np.random.shuffle(idx_k)
                                proportions = np.random.dirichlet(np.repeat(args.dir_cls_alpha, args.num_users))
                                proportions = np.array([p*(len(idx_j)<N/args.num_users) for p,idx_j in zip(proportions,idx_batch)])
                                proportions = proportions/proportions.sum()
                                proportions = (np.cumsum(proportions)*len(idx_k)).astype(int)[:-1]
                                idx_batch = [idx_j + idx.tolist() for idx_j,idx in zip(idx_batch,np.split(idx_k,proportions))]
                                min_size = min([len(idx_j) for idx_j in idx_batch])
                    elif args.partition_mode == 'uni':
                        for i in tqdm(range(args.num_users), total=args.num_users):
                            weights = torch.zeros(N)
                            proportions = np.random.dirichlet(np.repeat(args.dir_cls_alpha, K))
                            for k in range(K):
                                idx_k = np.where(np.array(dataset_train['category']) == k)[0]
                                weights[idx_k]=proportions[k]
                            weights[assigned_ids] = 0.0
                            idx_batch[i] = (torch.multinomial(weights, int(N/args.num_users), replacement=False)).tolist()
                            assigned_ids+=idx_batch[i]

                    for j in range(args.num_users):
                        np.random.shuffle(idx_batch[j])
                        dataidx_map[j] = idx_batch[j]
                    
                    args._idx_by_user = [dataidx_map[key] for key in dataidx_map]
                    
                    print(f" train split size: {[len(idxs) for idxs in args._idx_by_user]}")
                    args._tr_labels = np.array(dataset_train['category'])
                    print(f"    | train classes: "
                        f"{[f'{np.unique(args._tr_labels[idxs]).tolist()}' for idxs in args._idx_by_user]}")
                    dict_users = {index: set(inner_list) for index, inner_list in enumerate(args._idx_by_user)}

                elif args.noniid_type == 'quantity_skew':
                    args._tr_labels = np.array(dataset_train['labels'])
                    N = len(dataset_train)
                    least_samples = 50
                    min_size = 0
                    try_limit = 50
                    try_cnt = 0
                    while min_size < least_samples:
                        partition = (np.random.dirichlet(args.num_users * [args.dir_par_beta]) * N).astype(int)
                        min_size = np.min(partition)
                        try_cnt += 1
                        if try_cnt > try_limit and least_samples > 10:
                            least_samples -= 10
                        assert least_samples >= 0, 'least_samples should be larger than 0'

                    remaining_ids = list(range(N))
                    args._idx_by_user = []
                    # Create IDs based on the partition
                    for i, size in enumerate(partition):
                        # Sample IDs with replacement
                        sampled_ids = np.random.choice(remaining_ids, size=size, replace=False)
                        remaining_ids = list(set(remaining_ids) - set(sampled_ids))
                        args._idx_by_user.append(sampled_ids)
                    
                    print(f" train split size: {[len(idxs) for idxs in args._idx_by_user]}")
                    print(f"    | train classes: "
                        f"{[f'{np.unique(args._tr_labels[idxs]).tolist()}' for idxs in args._idx_by_user]}")
                    dict_users = {index: set(inner_list) for index, inner_list in enumerate(args._idx_by_user)}

                if args.freeze_datasplit:
                    with open(pik_path, 'wb') as f: 
                        dill.dump(dict_users, f)

    else:
        exit('Error: unrecognized dataset')
    
    # return args, dataset_train, dataset_test, dataset_val, dataset_public, dict_users
    if 'depthffm_fim' in args.model_heterogeneity or 'depthffm_hfim' in args.model_heterogeneity or 'depthffm_lgfim' in args.model_heterogeneity:
        return args, dataset_train, dataset_test, None, None, dict_users, dataset_fim
    else:
        return args, dataset_train, dataset_test, None, None, dict_users, None

###################### utils #################################################
## IID assign data samples for num_users (mnist, svhn, fmnist, emnist, cifar)
def iid(dataset, num_users):
    """
    Sample I.I.D. client data from dataset
    :param dataset:
    :param num_users:
    :return: dict of image index
    """
    print("Assigning training data samples (iid)")
    num_items = int(len(dataset)/num_users)
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    for i in range(num_users):
        dict_users[i] = set(np.random.choice(all_idxs, num_items, replace=False))
        all_idxs = list(set(all_idxs) - dict_users[i])
    return dict_users

## IID assign data samples for num_users (mnist, emnist, cifar); each user only has n(default:two) classes of data
def noniid(dataset, num_users, class_num=2):
    """
    Sample non-I.I.D client data from MNIST dataset
    :param dataset:
    :param num_users:
    :param num_shards: num_users * class_num
    :param num_imgs: len(dataset)/num_shards
    Notice: num_shards * num_imgs -> length of dataset, guarantee each label has same amount of imgs
    :return: each user only has two classes of data
    """
    num_shards = num_users * class_num
    num_imgs = int(len(dataset) / num_shards)
    print("Assigning training data samples (non-iid)")
    idx_shard = [i for i in range(num_shards)]
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}
    idxs = np.arange(num_shards*num_imgs)

    labels = np.array(dataset.to_pandas().label)
    labels = dataset.train_labels.numpy()

    # sort labels
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:,idxs_labels[1,:].argsort()]
    idxs = idxs_labels[0,:]

    # divide and assign
    for i in range(num_users):
        rand_set = set(np.random.choice(idx_shard, class_num, replace=False))
        idx_shard = list(set(idx_shard) - rand_set)
        for rand in rand_set:
            dict_users[i] = np.concatenate((dict_users[i], idxs[rand*num_imgs:(rand+1)*num_imgs]), axis=0)
    return dict_users

## IID assign data samples for num_users (mnist, emnist, cifar); each user only has n(default:two) classes of data
def noniid_arrow(dataset, num_users, class_num=2, iid_data_amplify=1):
    """
    Sample non-I.I.D client data from MNIST dataset
    :param dataset:
    :param num_users:
    :param num_shards: num_users * class_num
    :param num_imgs: len(dataset)/num_shards
    :param iid_data_amplify: decrease the num of shards, increase num of data for each client
    Notice: num_shards * num_imgs -> length of dataset, guarantee each label has same amount of imgs
    :return: each user only has two classes of data
    """
    num_shards = int(num_users * class_num / iid_data_amplify)
    num_imgs = int(len(dataset) / num_shards)
    print("Assigning training data samples (non-iid)")
    idx_shard = [i for i in range(num_shards)]
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}
    idxs = np.arange(num_shards*num_imgs)

    labels = np.array(dataset.to_pandas().label)[:num_shards*num_imgs]

    # sort labels
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:,idxs_labels[1,:].argsort()]
    idxs = idxs_labels[0,:]

    # divide and assign
    for i in range(num_users):
        rand_set = set(np.random.choice(idx_shard, class_num, replace=False))
        if num_users < (num_shards/class_num):
            idx_shard = list(set(idx_shard) - rand_set)
        for rand in rand_set:
            dict_users[i] = np.concatenate((dict_users[i], idxs[rand*num_imgs:(rand+1)*num_imgs]), axis=0)
    return dict_users

## generate a iid public dataset from dataset. 
def public_iid(dataset, args):
    """
    Sample I.I.D. public data from fashion MNIST dataset
    :param dataset:
    :param num_users:
    :return: dict of image index
    """
    if args.dataset == 'fmnist':
        labels = dataset.train_labels.numpy()
    elif args.dataset == 'cifar':
        labels = np.array(dataset.targets)
    else:
        labels = dataset.labels
    pub_set_idx = set()
    if args.pub_set > 0:
        for i in list(set(labels)):
            pub_set_idx.update(
                set(
                np.random.choice(np.where(labels==i)[0],
                                          int(args.pub_set/len(list(set(labels)))), 
                                 replace=False)
                )
                )
    # test_set_idx = set(np.arange(len(labels)))
    # test_set_idx= test_set_idx.difference(val_set_idx)
    return DatasetSplit(dataset, pub_set_idx)

def sample_dirichlet_train_data(dataset, args, no_participants, alpha=0.9):
    """
        Input: Number of participants and alpha (param for distribution)
        Output: A list of indices denoting data in CIFAR training set.
        Requires: cifar_classes, a preprocessed class-indice dictionary.
        Sample Method: take a uniformly sampled 10-dimension vector as parameters for
        dirichlet distribution to sample number of images in each class.
    """
    cifar_classes = {}
    for ind, x in enumerate(dataset):
        _, label = x
        if ind in args.poison_images or ind in args.poison_images_test:
            continue
        if label in cifar_classes:
            cifar_classes[label].append(ind)
        else:
            cifar_classes[label] = [ind]
    class_size = len(cifar_classes[0])
    per_participant_list = {}
    no_classes = len(cifar_classes.keys())

    for n in range(no_classes):
        random.shuffle(cifar_classes[n])
        sampled_probabilities = class_size * np.random.dirichlet(
            np.array(no_participants * [alpha]))
        for user in range(no_participants):
            no_imgs = int(round(sampled_probabilities[user]))
            sampled_list = cifar_classes[n][:min(len(cifar_classes[n]), no_imgs)]
            if user in per_participant_list:
                per_participant_list[user].extend(sampled_list)
            else:
                per_participant_list[user] = sampled_list
            cifar_classes[n] = cifar_classes[n][min(len(cifar_classes[n]), no_imgs):]

    return per_participant_list
