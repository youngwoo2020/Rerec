# here put the import lib
import os
import json
import time
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import defaultdict
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from generators.data import SeqDataset, SeqDatasetAllUser, Seq2SeqDatasetAllUser
from utils.utils import unzip_data, concat_data


class Generator(object):

    def __init__(self, args, logger, device):

        self.args = args
        self.aug_file = args.aug_file
        self.inter_file = args.inter_file
        self.dataset = args.dataset
        self.num_workers = args.num_workers
        self.bs = args.train_batch_size
        self.logger = logger
        self.device = device
        self.aug_seq = args.aug_seq

        self.logger.info("Loading dataset ... ")
        start = time.time()
        self._load_dataset()
        end = time.time()
        self.logger.info("Dataset is loaded: consume %.3f s" % (end - start))

    
    def _load_dataset(self):
        '''Load train, validation, test dataset'''
        if getattr(self.args, "split", "loo") == "temporal":
            return self._load_temporal()

        usernum = 0
        itemnum = 0
        User = defaultdict(list)    # default value is a blank list
        user_train = {}
        user_valid = {}
        user_test = {}
        # assume user/item index starting from 1
        f = open('./data/%s/handled/%s.txt' % (self.dataset, self.inter_file), 'r')
        for line in f:  # use a dict to save all seqeuces of each user
            u, i = line.rstrip().split(' ')
            u = int(u)
            i = int(i)
            usernum = max(u, usernum)
            itemnum = max(i, itemnum)
            User[u].append(i)
        
        self.user_num = usernum
        self.item_num = itemnum

        for user in tqdm(User):
            nfeedback = len(User[user]) - self.args.aug_seq_len
            #nfeedback = len(User[user])
            if nfeedback < 3:
                user_train[user] = User[user]
                user_valid[user] = []
                user_test[user] = []
            else:
                user_train[user] = User[user][:-2]
                user_valid[user] = []
                user_valid[user].append(User[user][-2])
                user_test[user] = []
                user_test[user].append(User[user][-1])
        
        self.train = user_train
        self.valid = user_valid
        self.test = user_test


    
    def _load_temporal(self):
        """Global time split (art/00_build_events.py): train < T1 <= valid < T2 <= test.

        train[u]   items before T1 ([0] = no training item; the padding id adds no loss
                   and keeps user u at row u-1, which LLM-ESR's similar-user file needs)
        valid      input = items before T1, target = first item in [T1, T2)
        test       input = items before T2, target = first item at/after T2
        Users without a target (or without any input item) are not evaluated.
        """
        base = os.path.join("data", self.dataset, "handled", "art")
        meta = json.load(open(os.path.join(base, "split_meta.json")))
        T1, T2 = meta["T1"], meta["T2"]
        User = defaultdict(list)
        usernum = itemnum = 0
        with open(os.path.join(base, "inter_time.txt")) as f:
            for line in f:
                u, i, t = map(int, line.split())
                User[u].append((i, t))
                usernum, itemnum = max(u, usernum), max(i, itemnum)
        self.user_num, self.item_num = usernum, itemnum
        self.train, self.valid, self.test = {}, {}, {}
        self.eval_valid, self.eval_test = [], []
        for u in range(1, usernum + 1):
            seq = User.get(u, [])
            before1 = [i for i, t in seq if t < T1]
            before2 = [i for i, t in seq if t < T2]
            v = [i for i, t in seq if T1 <= t < T2][:1]
            te = [i for i, t in seq if t >= T2][:1]
            self.train[u] = before1 if before1 else [0]
            self.valid[u], self.test[u] = v, te
            if v and before1:
                self.eval_valid.append(before1 + v)
            if te and before2:
                self.eval_test.append(before2 + te)
        self.logger.info(f"[temporal split] T1={meta.get('T1_date')} T2={meta.get('T2_date')} "
                         f"users={usernum} items={itemnum} valid users={len(self.eval_valid)} "
                         f"test users={len(self.eval_test)}")


    def make_trainloader(self):

        train_dataset = unzip_data(self.train, aug=self.args.aug, aug_num=self.args.aug_seq_len)
        self.train_dataset = SeqDataset(train_dataset, self.item_num, self.args.max_len, self.args.train_neg)

        train_dataloader = DataLoader(self.train_dataset,
                                      sampler=RandomSampler(self.train_dataset),
                                      batch_size=self.bs,
                                      num_workers=self.num_workers)
    

        return train_dataloader


    def make_evalloader(self, test=False):

        if getattr(self.args, "split", "loo") == "temporal":
            eval_dataset = self.eval_test if test else self.eval_valid
        elif test:
            eval_dataset = concat_data([self.train, self.valid, self.test])

        else:
            eval_dataset = concat_data([self.train, self.valid])

        self.eval_dataset = SeqDataset(eval_dataset, self.item_num, self.args.max_len, self.args.test_neg)
        eval_dataloader = DataLoader(self.eval_dataset,
                                    sampler=SequentialSampler(self.eval_dataset),
                                    batch_size=100,
                                    num_workers=self.num_workers)
        
        return eval_dataloader

    
    def get_user_item_num(self):

        return self.user_num, self.item_num
    

    def get_item_pop(self):
        """get item popularity according to item index. return a np-array

        pop_source=all   every interaction, including validation/test (old behaviour)
        pop_source=train training interactions only (no test information in the groups)
        """
        pop = np.zeros(self.item_num+1) # item index starts from 0
        if getattr(self.args, "pop_source", "all") == "train":
            for items in self.train.values():
                np.add.at(pop, items, 1)    # counts repeated items too
            pop[0] = 0
            return pop

        all_data = concat_data([self.train, self.valid, self.test])
        for items in all_data:
            pop[items] += 1     # old behaviour, kept so earlier runs reproduce

        return pop
    

    def get_user_len(self):
        """get sequence length according to user index. return a np-array"""
        all_data = concat_data([self.train, self.valid])
        lens = []

        for user in all_data:
            lens.append(len(user))

        return np.array(lens)



class GeneratorAllUser(Generator):

    def __init__(self, args, logger, device):

        super().__init__(args, logger, device)
    

    def make_trainloader(self):

        train_dataset = unzip_data(self.train, aug=self.args.aug, aug_num=self.args.aug_seq_len)
        self.train_dataset = SeqDatasetAllUser(self.args, train_dataset, self.item_num, self.args.max_len, self.args.train_neg)

        train_dataloader = DataLoader(self.train_dataset,
                                      sampler=RandomSampler(self.train_dataset),
                                      batch_size=self.bs,
                                      num_workers=self.num_workers)
        
        return train_dataloader

    

class Seq2SeqGeneratorAllUser(Generator):
    
    def __init__(self, args, logger, device):

        super().__init__(args, logger, device)
    

    def make_trainloader(self):

        train_dataset = unzip_data(self.train, aug=self.args.aug, aug_num=self.args.aug_seq_len)
        self.train_dataset = Seq2SeqDatasetAllUser(self.args, train_dataset, self.item_num, self.args.max_len, self.args.train_neg)

        train_dataloader = DataLoader(self.train_dataset,
                                      sampler=RandomSampler(self.train_dataset),
                                      batch_size=self.bs,
                                      num_workers=self.num_workers)
        
        return train_dataloader
    

    