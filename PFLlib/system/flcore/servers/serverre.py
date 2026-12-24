import copy
import time
import torch
import torch.nn as nn
import numpy
from flcore.clients.clientre import clientre
from flcore.servers.serverbase import Server
from threading import Thread
from torch.utils.data import DataLoader
from collections import defaultdict
from torch.optim.lr_scheduler import StepLR

def custom_collate_fn(batch):
    fused_protos, weight_label_tuples = zip(*batch)
    return torch.stack(fused_protos, dim=0), weight_label_tuples

def compress_tensor(t, bits):
    if bits >= 32:
        return t, 4 * t.numel()
    if bits == 16:
        return t.half().float(), 2 * t.numel()
    sc = t.abs().max().clamp(min=1e-12) / 127
    q = torch.round(t / sc).clamp(-127, 127)
    return q * sc, t.numel() + 4

from concurrent.futures import ThreadPoolExecutor

class FedRE(Server):
    def __init__(self, args, times):
        super().__init__(args, times)
        self.global_model = None
        self.set_slow_clients()
        self.set_clients(clientre)
        self.protos = None
        
        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating server and clients.")

        self.Budget = []
        self.CEloss = nn.CrossEntropyLoss()
        self.head_batch_size=args.head_batch_size
        self.head = copy.deepcopy(self.clients[0].model.head)
        self.opt_h = torch.optim.SGD(self.head.parameters(), lr=args.server_learning_rate)
        self.scheduler_h = StepLR(self.opt_h, step_size=50, gamma=0.5)
        self.algorithm = args.algorithm
        self.global_rounds = args.global_rounds
        self.bcast_bits = args.bcast_bits
        self.post_test = args.post_test
        self.workers = args.workers
        self.server_sched = args.server_sched
        self.bcast_bytes = 0
        self.upload_bytes = 0


    def train(self):
        for i in range(self.global_rounds+1):
            s_t = time.time()
            self.selected_clients = self.select_clients()
            self.bcast_bytes = 0
            self.upload_bytes = 0
            self.send_models()
            if i%self.eval_gap == 0:
                print(f"\n-------------Round number: {i}-------------")
                print("\nEvaluate personalized models")
                self.evaluate()  # Perform evaluation

            if self.workers > 1:
                with ThreadPoolExecutor(max_workers=self.workers) as ex:
                    list(ex.map(lambda c: c.train(), self.selected_clients))
            else:
                for client in self.selected_clients:
                    client.train()

            if self.post_test and i % self.eval_gap == 0:
                rng = (torch.get_rng_state(), numpy.random.get_state())
                _, n, c, _ = self.test_metrics()
                print("[post] round {} acc {:.4f}".format(i, sum(c) / sum(n)))
                torch.set_rng_state(rng[0])
                numpy.random.set_state(rng[1])
            self.receive_entangle_rep()
            self.train_head()
            if self.server_sched:
                self.scheduler_h.step()
            print(f"[comm] round {i} bcast_bytes {self.bcast_bytes} upload_bytes {self.upload_bytes}")
            self.Budget.append(time.time() - s_t)
            print('-'*25, 'time cost', '-'*25, self.Budget[-1])

        print("\nBest accuracy.")
        print(max(self.rs_test_acc))
        print("\nAverage time cost per round.")
        print(sum(self.Budget[1:])/len(self.Budget[1:]))

        self.save_results()  # Save results


    def send_models(self):
        assert (len(self.clients) > 0)
        for client in self.clients:
            start_time = time.time()
            for new_param, old_param in zip(self.head.parameters(), client.model.head.parameters()):
                val, nbytes = compress_tensor(new_param.data, self.bcast_bits)
                old_param.data = val.clone()
                self.bcast_bytes += nbytes
            client.send_time_cost['num_rounds'] += 1
            client.send_time_cost['total_cost'] += 2 * (time.time() - start_time)

    def receive_entangle_rep(self):
        assert (len(self.selected_clients) > 0)
        self.uploaded_entangle_rep = []
        if self.workers > 1:
            with ThreadPoolExecutor(max_workers=self.workers) as ex:
                all_reps = list(ex.map(lambda c: c.entangle_rep(), self.selected_clients))
        else:
            all_reps = [c.entangle_rep() for c in self.selected_clients]
        for client_batchentangle_rep in all_reps:
            for rep_t, tuples in client_batchentangle_rep:
                self.upload_bytes += 4 * rep_t.numel() + 8 * len(tuples)
            self.uploaded_entangle_rep.extend(client_batchentangle_rep)


    def train_head(self):
        entangle_rep_loader = DataLoader(self.uploaded_entangle_rep, self.head_batch_size, drop_last=False, shuffle=True, collate_fn=custom_collate_fn)
        if torch.cuda.device_count() > 1:
            self.head = nn.DataParallel(self.head)

        for epoch in range(1):
            total_loss = 0
            for entangle_rep, weight_label_tuples in entangle_rep_loader:
                entangle_rep = entangle_rep.to(self.device)
                pred = self.head(entangle_rep)
                loss = 0.0
                for i in range(len(pred)):
                    total_sample_loss = 0.0
                    for weight, label in weight_label_tuples[i]:
                        label = torch.tensor([label], dtype=torch.long, device=self.device)
                        single_loss = weight * self.CEloss(pred[i].unsqueeze(0), label)
                        total_sample_loss += single_loss
                    loss += total_sample_loss
                self.opt_h.zero_grad()
                loss.backward()
                self.opt_h.step()
                total_loss += loss.item()
            print(f"Epoch {epoch + 1}, Loss: {total_loss / len(entangle_rep_loader)}")
            


