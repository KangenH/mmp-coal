import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .mmp_ae import ae_loss_function, AutoEncoder
from .NNdef import ResBlock

Rv = 461.
Rd = 287.
cp = 1004.
Lv = 2.5e6
exp = lambda x: np.e ** x
func_es = lambda T     : 2.53e11 * exp(- 5.42e3 / T)
func_e  = lambda p,  qv: qv * p * Rv / (Rd + (Rv-Rd)*qv)
func_pT = lambda pi, th: (1e5 * pi**(cp/Rd), th * pi)


def growth_rate_fact(pi, th):
    p, T = func_pT(pi, th)
    ka = 2.4e-2
    D = 2.11e-5 * (101325 / p) * (T / 273.15) ** 1.94
    fd = (Rv * T) / (func_es(T) * D)
    fk = (Lv / (Rv * T) - 1) * Lv / (ka * T)
    return 4*np.pi / (fd + fk)

def supsat_relax_fact(pi, th, qv):
    p, T = func_pT(pi, th)
    # sat_ratio = func_e(p, qv) / func_es(T)
    f1 = 0.622 / (0.622 + 0.378*qv) / qv
    f2 = Lv**2 / (cp * Rv * T**2)
    return (f1 + f2) #* sat_ratio

def get_Sint(state, dt):
    pi, th, qv, sfn11 = [state[k] for k in ['pi', 'th', 'qv', 'sfn11']]
    p, T = func_pT(pi, th)
    S0 = func_e(p, qv) / func_es(T) - 1
    Rw = supsat_relax_fact(pi, th, qv) * sfn11
    return (1 - exp(-Rw*dt)) / (Rw + _eps) * S0


def mag_loss(x_pred, x_true, log_thres=1e-20, lin_factor=1.):
    log_ = lambda x: torch.log1p(F.relu(x) / log_thres)
    maxx = lambda x: x.max(dim=-2, keepdim=True).values
    maxm = torch.maximum(maxx(x_pred), maxx(x_true))
    trans_max = lambda x: x / maxm
    return F.mse_loss(log_(x_pred), log_(x_true)) + lin_factor * F.mse_loss( trans_max(x_pred), trans_max(x_true) )

class PSDEmulator(nn.Module):
        
    def __init__(self, scheme='mmp', n=4, emulator='ml'):
        super().__init__()
        self.ae = AutoEncoder(scheme=scheme, n=n)
        if   emulator == 'ml':
            self.emulator = NWIEmulator(LogisticModel(n))
        elif emulator == 'kk2000' and scheme == 'cr' and n == 4:
            self.emulator = NWIEmulator(KK2000(self.ae.encoder))
        else:
            raise Exception('Undefined processor.')
        self.loss = 0

    def prepare_input(self, state, state_true=None):
        state['nwi'] = self.ae.encode(state['ff1i'])
        state_train = None if state_true is None else {
            'nwi': self.ae.encode(state_true['ff1i']),
            'r_coal': self.ae.encode(state_true['r_coal']),
            'pi': state_true['pi'],
            'th': state_true['th'],
            'qv': state_true['qv'],
        }
        return state, state_train

    def process_output(self, new_state, state_true=None, loss_emul=True, loss_psd=True, loss_ae=True):
        log_ff1i = self.ae.decode(new_state['nwi'])
        new_state['ff1i'] = log_ff1i.exp()
        if state_true is not None:
            self.loss = 0
            if loss_psd:
                self.loss += .5e-2 * ae_loss_function(state_true['ff1i'], log_ff1i, wf_mat=self.ae.encoder.wf_mat())
                self.loss += .5e-3 * self.ae.loss()
                if loss_ae:
                    log_ff1i_ae = self.ae(state_true['ff1i'])
                    self.loss += .5e-1 * ae_loss_function(state_true['ff1i'], log_ff1i_ae, wf_mat=self.ae.encoder.wf_mat())
            if loss_emul: self.loss += self.emulator.loss
        return new_state
        
    
    def forward(self, state, dt, state_true=None, loss_emul=True, loss_psd=True, loss_ae=True, **loss_flags):
        state, state_train = self.prepare_input(state, state_true)
        new_state = self.emulator.forward(state, dt, state_true=state_train, **loss_flags)
        return self.process_output(new_state, state_true, loss_emul, loss_psd, loss_ae)

    def rollout(self, state, dt, n_steps=1, state_true_list=None, loss_emul=True, loss_psd=True, loss_ae=True, **loss_flags):
        state, state_train = self.prepare_input(state, state_true_list)
        new_state = self.emulator.rollout(state, dt, n_steps, state_true_list=state_train, **loss_flags)
        return self.process_output(new_state, state_true_list, loss_emul, loss_psd, loss_ae)
        

class NWIEmulator(nn.Module):

    def __init__(self, operator):
        super().__init__()
        self.op_coal = operator
        self.loss = 0

    def forward(self, state, dt, state_true=None, loss_nwi=True, loss_coal=True):
        _training = (state_true is not None)
        p, T = func_pT(state['pi'], state['th'])
        rho = p / (Rd * T)
        
        rate_true = {k: None for k in ['coal']}
        if _training:
            rate_true['coal'] = rho[...,None] * state_true['r_coal']
        tend_coal = self.op_coal(rho[...,None] * state['nwi'], rate_true['coal']) / rho[...,None]

        new_state = {
            'nwi': state['nwi'] + tend_coal * dt,
            'pi' : state['pi'],
            'th' : state['th'],
            'qv' : state['qv'],
        }
        for k in ['nwi']:
            new_state[k] = torch.where( new_state[k] < 0, 0, new_state[k] )
        
        if _training:
            self.loss = 0
            norm_ = lambda x: x / x.sum(dim=-1, keepdim=True)
            transform = lambda x: torch.log(x + 1e-20) # 1e-10
            if loss_nwi :
                self.loss += 1e9 * F.mse_loss(new_state['nwi'], state_true['nwi'])
                self.loss += F.mse_loss(norm_(new_state['nwi']), norm_(state_true['nwi']) )
                self.loss += 1e-2 * F.mse_loss(transform(new_state['nwi']), transform(state_true['nwi']) )
            if loss_coal: self.loss += 1e-1 * self.op_coal.loss
        return new_state

    def rollout(self, state, dt, n_steps=1, state_true_list=None, **loss_flags):
        state_log = [state]
        loss_log = []
        _training = (state_true_list is not None)
        for i in range(n_steps):
            state_true = {k: (v[i] if k in ['r_coal'] else v[i+1]) for (k, v) in state_true_list.items()} if _training else None
            state = self.forward(state, dt, state_true, **loss_flags)
            state_log.append(state)
            if _training: loss_log.append(self.loss)
        if _training: self.loss = sum(loss_log) / len(loss_log)
        return {k: torch.stack([ _state[k] for _state in state_log ]) for k in state_log[1].keys()}

exp_ = lambda t: torch.where(t > 30, 30, t).exp()
class LogisticModel(nn.Module):
    
    def __init__(self, in_features):
        super().__init__()
        out_features = in_features - 1
        hidden_features = 256
        self.stack = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            *(ResBlock(num_features=hidden_features, dropout=0.2) for _ in range(5)),
        )
        self.auto_layer = nn.Linear(hidden_features, out_features)
        self.acre_layer = nn.Linear(hidden_features, out_features)
        self.thres_in_layer  = nn.Linear(hidden_features, out_features)
        self.thres_out_layer = nn.Linear(hidden_features, out_features)
        self.loss = 0
        
    def forward(self, h0, ht_true=None):
        _training = (ht_true is not None)
        log_h0 = torch.log(h0 + 1e-20)
        if _training:
            log_h0 += 1e-2 * torch.randn(log_h0.shape, device=log_h0.device)
        _h = self.stack(torch.log(h0 + 1e-20))
        log_auto, log_acre, log_thres_in, log_thres_out = self.auto_layer(_h), self.acre_layer(_h), self.thres_in_layer(_h), self.thres_out_layer(_h)
        # thres_in, thres_out = 1 / (1 + log_thres_in.exp()), 1 / (1 + (-log_thres_out).exp())
        thres_in, thres_out = -1e-7, 0
        
        uc  = torch.cumsum(h0                [:,:-1], dim=1)
        ucr = torch.cumsum(h0.flip(dims=(1,))[:,:-1], dim=1).flip(dims=(1,))
        q = torch.sum(h0, axis=1, keepdim=True)
        ut = exp_(log_acre) * q**2 * F.relu( (uc/q - thres_in) * (ucr/q - thres_out) )
        ht = torch.cat([ ut[:,:1], ut[:,1:] - ut[:,:-1], -ut[:,-1:] ], axis=1)

        if _training:
            ut_true = F.relu( torch.cumsum(ht_true[...,:-1], dim=-1) )
            transform = lambda x: torch.log(x + 1e-20)
            maxx = lambda u: u.max(axis=0, keepdim=True).values
            var = lambda x: torch.var(x, dim=0).sum()
            maxm = torch.maximum(maxx(ut_true), maxx(ut))
            trans_max = lambda x: x / maxm
            punishments = var(log_auto) + 10*var(log_acre) + var(log_thres_in) + var(log_thres_out)
            # punishments += 1e-1 * ( F.relu(thres_in) +  F.relu(1 - thres_out) ).sum()
            self.loss = 1e-2 * punishments + F.mse_loss(transform(ut), transform(ut_true)) + 1e3 * F.mse_loss( trans_max(ut), trans_max(ut_true) )
        return ht

mass_crit = 4/3 * np.pi * 1e3 * (25e-6)**3 
class KK2000(nn.Module):
    
    def __init__(self, encoder):
        super().__init__()
        param = lambda x: nn.Parameter( torch.tensor(x + 1e-1*np.random.randn(), dtype=torch.float32) )
        self.auto_qc_power = param( 2.47)
        self.auto_nc_power = param(-1.79)
        self.auto_log_fact = param(0) # param(np.log(1350))
        self.acre_qc_power = param(1.15)
        self.acre_qr_power = param(1.15)
        self.acre_log_fact = param(0) # param(np.log(67))
        self.register_buffer('mat_mmwp2mom', encoder.mat_mmwp2mom().clone().detach())
        self.register_buffer('mat_mom2mmwp', encoder.mat_mom2mmwp().clone().detach())
        self.loss = 0
        
    def forward(self, h0, ht_true=None):
        _training = (ht_true is not None)
        _eps = 1e-60
        h_mom = h0 @ self.mat_mmwp2mom
        nr, qr, nc, qc = h_mom[...,0], h_mom[...,1], h_mom[...,2], h_mom[...,3]
        auto = self.auto_log_fact.exp() * (qc ** self.auto_qc_power) * (nc ** self.auto_nc_power)
        acre = self.acre_log_fact.exp() * (qc ** self.acre_qc_power) * (qr ** self.acre_qr_power)
        qr_tend = auto + acre
        nr_tend = auto / mass_crit
        qc_tend = - qr_tend
        nc_tend = nc * qc_tend / qc
        ht_mom = torch.stack([ nr_tend, qr_tend, nc_tend, qc_tend ], axis=1)
        ht = ht_mom @ self.mat_mom2mmwp
        
        if _training:
            norm_factor = torch.stack([ nr+nc, qr+qc, nr+nc, qr+qc ], axis=1)
            self.loss = 1e8 * F.mse_loss(ht_mom / norm_factor, (ht_true @ self.mat_mmwp2mom) / norm_factor)
            self.loss += 1e-1 * ( (self.auto_qc_power-2)**2 + (self.auto_nc_power+1)**2 + self.auto_log_fact**2 +
                                  (self.acre_qc_power-1)**2 + (self.acre_qr_power-1)**2 + self.acre_log_fact**2 )
        return ht
