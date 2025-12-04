import numpy as np
import xarray as xr
import torch
import torch.nn as nn
import gc
from .cuda_info import *
from .mmp_ae import *
from .mmp_processor import *
from torch.utils.data import DataLoader
from tqdm.notebook import tqdm

from torch.utils.data import Dataset
class XArrayDataset(Dataset):
    def __init__(self, dataObj):
        self.dataObj = dataObj.load()
        self.len = dataObj.ndata.shape[0]
        self.device = 'cpu'
    def __len__(self):
        return self.len
    def __getitem__(self, idx):
        return self.tnsr(self.dataObj.isel(ndata=idx).data)
    def tnsr(self, nparray):
        return torch.tensor(nparray, dtype=torch.float32).to(self.device)
    def to(self, device):
        self.device = device
        return self

class DictDataset(XArrayDataset):
    def __init__(self, ds, keys=None):
        super().__init__(ds)
        self.keys = list( ds.data_vars ) if keys is None else keys
    def __getitem__(self, idx):
        return {k: self.tnsr( self.dataObj[k].isel(ndata=idx).data ) for k in self.keys}

def segment_ds(ds, seg_len, keys=['ff1i']):
    num_segs = len(ds.time) // seg_len
    ds_truncated = ds.isel(time=slice(0, num_segs * seg_len))
    nds = xr.Dataset()
    for k in keys:
        arr = ds_truncated[k].data
        arr_seg = arr.reshape(num_segs, seg_len, *arr.shape[1:]).swapaxes(0, 1)
        arr_combined = arr_seg.reshape(seg_len, num_segs * arr.shape[1], *arr.shape[2:])
        dims = ('time', 'ndata') if arr.ndim == 2 else ('time', 'ndata', 'bin')
        nds[k] = dims, arr_combined
    return nds


ds_training = xr.open_dataset('./dataset/dataset_training.nc')
ds_training_coal = xr.open_dataset('./dataset/dataset_training_coal_30s.nc')

san = lambda g: np.all([np.all(np.isfinite(x)) for x in g])
def train_model(model, dataset, loss_fn=(lambda model, x: 0),
                epochs=10, batch_size=256, device='cpu', lr=1e-3,
                parameters=None, adjust_grad=(lambda model: None) ):
    model = model.train().to(device)
    parameters = model.parameters() if parameters is None else parameters
    optimizer = torch.optim.Adam(parameters, lr=lr, weight_decay=1e-4)
    train_dataloader = DataLoader(dataset.to(device), batch_size=batch_size, shuffle=True, drop_last=True)
    best_loss = float('inf')
    best_model = {k: v.clone() for k, v in model.state_dict().items()}
    for epoch in range(epochs):
        progress_bar = tqdm(
            train_dataloader,
            desc=f"Epoch {epoch+1}/{epochs}",
            leave=False
        )
        loss_arr = []
        for data in progress_bar:
            loss = loss_fn(model, data)
            optimizer.zero_grad()
            loss.backward()
            adjust_grad(model)
            loss_arr.append(to_np(loss))
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.)
            if not san([to_np(p.grad) for p in parameters]): continue
            optimizer.step()
            progress_bar.set_postfix({
                "loss": f"{loss.item():.4f}",
            })
        epoch_loss = sum(loss_arr) / len(loss_arr)
        print(f'Epoch {epoch+1}/{epochs} loss = {epoch_loss} {"*" if epoch_loss < best_loss else ""}')
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_model = {k: v.clone() for k, v in model.state_dict().items()}
        if (not np.isfinite(epoch_loss)) or epoch_loss > best_loss * 1.5:
            model.load_state_dict(best_model)
            print('rolling back')
    model.load_state_dict(best_model)
    return model.eval().to('cpu')


def train_ae_model(model, epochs=10, batch_size=256, device='cpu', lr=1e-3):
    def loss_fn(model, x):
        log_xhat = model(x)
        return ae_loss_function(x, log_xhat, wf_mat=model.encoder.wf_mat()) + 1e-2 * model.loss()
    if isinstance(model.encoder, MomentMMPEncoder):
        model.encoder.is_constrain = True
    model = train_model(model, XArrayDataset(ds_training.ff1i), loss_fn, epochs, batch_size, device, lr)
    if isinstance(model.encoder, MomentMMPEncoder):
        model.encoder.is_constrain = False
    return model

def train_ae_full(ae, device='cpu', fname='./scratch/ae.pth'):
    train_ae_model(ae, epochs=10, batch_size=128, device=device)
    train_ae_model(ae, epochs=2, batch_size=1024, device=device)
    torch.save(ae.state_dict(), fname)
    return ae


def train_emulator(model, rollout_length=1, epochs=10, batch_size=256, device='cpu', lr=1e-4,
                   parameters=None, adjust_grad=(lambda model: None), **loss_flags):
    gc.collect()
    torch.cuda.empty_cache()
    def loss_fn(model, x):
        x = {k: v.transpose(0, 1) for (k, v) in x.items()}
        rollout_state_input = {k: v[0] for (k, v) in x.items()}
        model.rollout(rollout_state_input, state_true_list=x, n_steps=rollout_length, dt=ds_training_coal.dt, **loss_flags)
        return model.loss
    ds_combined = segment_ds(ds_training_coal.isel(ndata=slice(None,None,8)), seg_len=rollout_length+1, keys=['ff1i', 'r_coal', 'pi', 'th', 'qv'])
    model = model.to(device)
    result = train_model(model, DictDataset(ds_combined), loss_fn, epochs, batch_size, device, lr,
                         parameters=parameters, adjust_grad=adjust_grad)
    del ds_combined
    return result

def train_emulator_step0(model, **kwargs):
    return train_emulator(model, parameters=model.emulator.parameters(), loss_nwi=False, loss_psd=False, **kwargs)

def train_emulator_step1(model, **kwargs):
    return train_emulator(model, parameters=model.emulator.parameters(), loss_psd=False, **kwargs)

def train_emulator_step2(model, **kwargs):
    return train_emulator(model, parameters=model.ae.decoder.parameters(), loss_nwi=False, **kwargs)
    
def train_emulator_step3(model, **kwargs):
    return train_emulator(model, parameters=nn.ModuleList([model.emulator, model.ae.decoder]).parameters(), **kwargs)

def train_emulator_step4(model, grad_factor=1e-4, **kwargs):
    return train_emulator(model, parameters=model.parameters(),
                          adjust_grad=(lambda model: model.ae.encoder.adjust_grad(grad_factor)), **kwargs)

def train_emulator_full(psd_emulator, dev='cpu', fname='./scratch/emul.pth'):

    kwargs = dict(device=dev, batch_size=256)
    train_emulator_step0(psd_emulator, rollout_length=1, epochs=2, lr=1e-2, **kwargs)
    # torch.save(psd_emulator.state_dict(), f'{fname}.step0')
    
    for n in [1, 2, 5, 20, 40]:
        train_emulator_step1(psd_emulator, rollout_length=n, epochs=n, lr=1e-4, **kwargs)
    # torch.save(psd_emulator.state_dict(), f'{fname}.step1')
    
    train_emulator_step2(psd_emulator, epochs=5,  rollout_length=1,  lr=1e-4, **kwargs)
    train_emulator_step2(psd_emulator, epochs=10, rollout_length=80, lr=1e-4, **kwargs)
    # torch.save(psd_emulator.state_dict(), f'{fname}.step2')
    
    for n in [1, 2, 5, 20, 40]:
        train_emulator_step3(psd_emulator, rollout_length=n, epochs=n, lr=.5e-4, **kwargs)
        
    torch.save(psd_emulator.state_dict(), fname)
    return psd_emulator


def main():

    # pre-train autoencoders
    for n in [4]:
     for scheme in ['mmp', 'cr', 'mom']:
        try:
            ae = AutoEncoder(scheme=scheme, n=n)
            train_ae_full(ae, device='cuda:3', fname=f'./scratch/ae_{n}{scheme}.pth')
        except:
            print(f'Skipping {n}{scheme}')

    # train the reduced-order model
    for n in [4]:
     for scheme in ['mmp', 'cr', 'mom']:
      for emulator in (['ml', 'kk2000'] if n == 4 and scheme == 'cr' else ['ml']):
        try:
            psd_emulator = PSDEmulator(scheme=scheme, n=n, emulator=emulator)
            load_nn(psd_emulator.ae, f'./scratch/ae_{n}{scheme}.pth') # load pre-trained autoencoder
            train_emulator_full(psd_emulator, dev='cuda:3', fname=f'./scratch/emul_{n}{scheme}_{emulator}.pth')
        except:
            print(f'Skipping {n}{scheme} {emulator}')

            
if __name__ == '__main__':
    main()
            
