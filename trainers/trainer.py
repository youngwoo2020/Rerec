# here put the import lib
import os
import random
import numpy as np
import torch
from tqdm import trange
from utils.earlystop import EarlyStoppingNew
from utils.utils import get_n_params
from models.LLMESR import LLMESR_SASRec, LLMESR_Bert4Rec, LLMESR_GRU4Rec
from models.SASRec import SASRec_seq
from models.ART import ART_SASRec



class Trainer(object):
    def _load_best_for_eval(self, ckpt_path=None):
      """Load best checkpoint saved by EarlyStoppingNew for eval/test."""
      if ckpt_path is None:
          ckpt_path = os.path.join(self.args.output_dir, "pytorch_model.bin")
      if not os.path.exists(ckpt_path):
          self.logger.warning(f"[WARN] Best checkpoint not found: {ckpt_path}")
          return False
      checkpoint = torch.load(ckpt_path, map_location=self.device)
      state_dict = checkpoint.get("state_dict", checkpoint)
      self.model.load_state_dict(state_dict, strict=False)
      self.logger.info(f"[OK] Loaded best checkpoint from: {ckpt_path}")
      return True

    def __init__(self, args, logger, writer, device, generator):

        self.args = args
        self.logger = logger
        self.writer = writer
        self.device = device
        self.user_num, self.item_num = generator.get_user_item_num()
        self.start_epoch = 0    # define the start epoch for keepon training

        self.logger.info('Loading Model: ' + args.model_name)
        self._create_model()
        logger.info('# of model parameters: ' + str(get_n_params(self.model)))

        self._set_optimizer()
        self._set_scheduler()
        self._set_stopper()

        if args.keepon:
            self._load_pretrained_model()

        self.loss_func = torch.nn.BCEWithLogitsLoss()
        
        self.train_loader = generator.make_trainloader()
        self.valid_loader = generator.make_evalloader()
        self.test_loader = generator.make_evalloader(test=True)
        self.generator = generator

        # get item pop and user len
        self.item_pop = generator.get_item_pop()
        self.user_len = generator.get_user_len()

        #self.watch_metric = 'NDCG@10'  # use which metric to select model
        self.watch_metric = args.watch_metric

    
    def _create_model(self):
        '''create your model'''
        if self.args.model_name == "llmesr_sasrec":
            self.model = LLMESR_SASRec(self.user_num, self.item_num, self.device, self.args)
        elif self.args.model_name == "sasrec":
            self.model = SASRec_seq(self.user_num, self.item_num, self.device, self.args)
        elif self.args.model_name == "art_sasrec":
            self.model = ART_SASRec(self.user_num, self.item_num, self.device, self.args)
        elif self.args.model_name == "llmesr_gru4rec":
            self.model = LLMESR_GRU4Rec(self.user_num, self.item_num, self.device, self.args)
        elif self.args.model_name == "llmesr_bert4rec":
            self.model = LLMESR_Bert4Rec(self.user_num, self.item_num, self.device, self.args)
        else:
            raise ValueError
        
        self.model.to(self.device)
    

    def _load_pretrained_model(self):

        self.logger.info("Loading the trained model for keep on training ... ")
        checkpoint_path = os.path.join(self.args.keepon_path, 'pytorch_model.bin')

        model_dict = self.model.state_dict()
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        pretrained_dict = checkpoint['state_dict']

        # filter out required parameters
        new_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict.keys()}
        model_dict.update(new_dict)
        # Print: how many parameters are loaded from the checkpoint
        self.logger.info('Total loaded parameters: {}, update: {}'.format(len(pretrained_dict), len(new_dict)))
        self.model.load_state_dict(model_dict)  # load model parameters
        self.optimizer.load_state_dict(checkpoint['optimizer']) # load optimizer
        self.scheduler.load_state_dict(checkpoint['scheduler']) # load scheduler
        self.start_epoch = checkpoint['epoch']  # load epoch

    
    def _set_optimizer(self):

        self.optimizer = torch.optim.Adam(self.model.parameters(), 
                                          lr=self.args.lr,
                                          weight_decay=self.args.l2,
                                          )

    
    def _set_scheduler(self):

        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer,
                                                         step_size=self.args.lr_dc_step,
                                                         gamma=self.args.lr_dc)


    def _set_stopper(self):

        self.stopper = EarlyStoppingNew(patience=self.args.patience, 
                                     verbose=False,
                                     path=self.args.output_dir,
                                     trace_func=self.logger)


    def _train_one_epoch(self, epoch):

        return NotImplementedError
    

    def _prepare_train_inputs(self, data):
        """Prepare the inputs as a dict for training"""
        assert len(self.generator.train_dataset.var_name) == len(data)
        inputs = {}
        for i, var_name in enumerate(self.generator.train_dataset.var_name):
            inputs[var_name] = data[i]

        return inputs
    

    def _prepare_eval_inputs(self, data):
        """Prepare the inputs as a dict for evaluation"""
        inputs = {}
        assert len(self.generator.eval_dataset.var_name) == len(data)
        for i, var_name in enumerate(self.generator.eval_dataset.var_name):
            inputs[var_name] = data[i]

        return inputs


    def eval(self, epoch=0, test=False):

        return NotImplementedError


    # ---------------- per-epoch resume checkpoint ----------------
    # With --resume_file PATH, the full training state is written to PATH after
    # every epoch (tmp file + rename, so a disconnect never leaves a half file):
    # model, optimizer, scheduler, early-stopping state, per-epoch results, the
    # best weights so far, and the python/numpy/torch/CUDA random states.
    # If PATH exists when training starts, training continues from the epoch
    # after the saved one. Frozen parameters (requires_grad=False, e.g. the
    # frozen LLM item embedding) are not stored: they never change and are
    # rebuilt from itm_emb_np.pkl when the model is created.
    def _trainable_state(self, model):
        frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k not in frozen}

    def _load_trainable_state(self, model, state):
        missing, unexpected = model.load_state_dict(state, strict=False)
        frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
        bad = [k for k in missing if k not in frozen]
        if bad or unexpected:
            raise RuntimeError(f"resume checkpoint does not match the model (missing {bad[:5]}, unexpected {list(unexpected)[:5]})")

    def _save_resume(self, epoch, res_list, model):
        path = getattr(self.args, "resume_file", "")
        if not path:
            return
        st = self.stopper
        if st.best_epoch == epoch or self._best_state is None:   # new best this epoch
            self._best_state = self._trainable_state(model)
        ckpt = {
            "version": 1,
            "epoch": epoch,
            "model": self._trainable_state(model),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "stopper": {"counter": st.counter, "best_score": st.best_score,
                        "best_epoch": st.best_epoch, "early_stop": st.early_stop},
            "best_model": self._best_state,
            "res_list": res_list,
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
            "seed": self.args.seed, "model_name": self.args.model_name,
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            torch.save(ckpt, f)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)

    def _load_resume(self, model):
        """Returns (next_epoch, res_list) or None if there is nothing to resume."""
        path = getattr(self.args, "resume_file", "")
        if not path or not os.path.exists(path):
            return None
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:      # unreadable (e.g. truncated): keep it aside, start over
            self.logger.warning(f"[RESUME] cannot read {path} ({e}); starting this seed from epoch 0")
            os.replace(path, path + ".bad")
            return None
        if ckpt.get("seed") != self.args.seed or ckpt.get("model_name") != self.args.model_name:
            raise RuntimeError(f"{path} belongs to another run (seed {ckpt.get('seed')}, {ckpt.get('model_name')})")
        # best weights -> pytorch_model.bin (it may be newer than the checkpoint or half written)
        self._best_state = ckpt["best_model"]
        self._load_trainable_state(model, self._best_state)
        s = ckpt["stopper"]
        st = self.stopper
        st.counter, st.best_score, st.best_epoch, st.early_stop = s["counter"], s["best_score"], s["best_epoch"], s["early_stop"]
        st.save_checkpoint(st.best_score, model, self.optimizer, self.scheduler, st.best_epoch)
        # current weights / optimizer / scheduler
        self._load_trainable_state(model, ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        r = ckpt["rng"]
        random.setstate(r["python"]); np.random.set_state(r["numpy"]); torch.set_rng_state(r["torch"])
        if r["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(r["cuda"])
        self.logger.info(f"[RESUME] continuing after epoch {ckpt['epoch']} "
                         f"(best epoch {st.best_epoch}, patience counter {st.counter}) from {path}")
        return ckpt["epoch"] + 1, ckpt["res_list"]

    def _remove_resume(self):
        path = getattr(self.args, "resume_file", "")
        for p in (path, path + ".tmp"):
            if p and os.path.exists(p):
                os.remove(p)

    def train(self):


        model_to_save = self.model.module if hasattr(self.model, 'module') else self.model  # Only save the model it-self
        self.logger.info("\n----------------------------------------------------------------")
        self.logger.info("********** Running training **********")
        self.logger.info("  Batch size = %d", self.args.train_batch_size)
        res_list = []
        train_time = []
        self._best_state = None
        first_epoch = self.start_epoch
        last_epoch = self.start_epoch + int(self.args.num_train_epochs)

        resumed = self._load_resume(model_to_save)
        if resumed is not None:
            first_epoch, res_list = resumed
            if self.stopper.early_stop:
                first_epoch = last_epoch     # it had already stopped: go straight to test
        elif getattr(self.args, "eval_init", False):
            # how good is the model before any training (text-initialised embeddings only)?
            self.eval(epoch=-1)

        for epoch in trange(first_epoch, last_epoch, desc="Epoch"):

            t = self._train_one_epoch(epoch)
            
            train_time.append(t)

            # evluate on validation per 20 epochs
            if (epoch % 1) == 0:
                
                metric_dict = self.eval(epoch=epoch)
                res_list.append(metric_dict)
                #self.scheduler.step()
                self.stopper(metric_dict[self.watch_metric], epoch, model_to_save, self.optimizer, self.scheduler)
                self._save_resume(epoch, res_list, model_to_save)
                if os.environ.get("RESUME_TEST_DIE_AFTER") == str(epoch):   # for testing resume only
                    os._exit(3)

                if self.stopper.early_stop:

                    break
        
        best_epoch = self.stopper.best_epoch
        best_res = res_list[best_epoch - self.start_epoch]
        self.logger.info('')
        self.logger.info('The best epoch is %d' % best_epoch)
        self.logger.info('The best results are NDCG@10: %.5f, HR@10: %.5f' %
                    (best_res['NDCG@10'], best_res['HR@10']))
        

        self.logger.info('Trained epochs: %d (stopped early: %s)' %
                    (len(res_list), self.stopper.early_stop))
        self._load_best_for_eval()
        # pass the best epoch so the [TEST] line shows which checkpoint was tested
        # (before this, eval() used its default epoch=0 and every run printed epoch=0)
        res = self.eval(epoch=best_epoch, test=True)
        self._remove_resume()     # this seed is finished
        return res, best_epoch
    


    def test(self):
        """Do test directly. Set the output dir as the path that save the checkpoint"""
        self._load_best_for_eval() 
        res = self.eval(test=True)

        return res, -1



    def get_model(self):

        return self.model

    
    def get_model_param_num(self):

        total_num = sum(p.numel() for p in self.model.parameters())
        trainable_num = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        freeze_num = total_num - trainable_num

        return freeze_num, trainable_num


