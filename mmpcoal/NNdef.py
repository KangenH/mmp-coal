import torch
import torch.nn as nn
import torch.nn.functional as F
# from pysbm import *
from .bin_info import bin_size, CR_mask

_eps = torch.finfo(torch.float32).tiny
_max = torch.finfo(torch.float32).max
batch_args = dict(dim=0, keepdims=True)
s_sum  = lambda a: torch.sum (a, dim=-1, keepdims=True)
b_mean = lambda a: torch.mean(a, **batch_args)
b_sum  = lambda a: torch.sum (a, **batch_args)
b_std  = lambda a: torch.std (a, **batch_args)
b_nanmean = lambda a: torch.nanmean(a, **batch_args)

pmlog = lambda x: torch.where(x.abs() < 1e-3, x, torch.sign(x) * torch.log1p(x.abs()))
pmexp = lambda x: torch.where(x.abs() < 1e-3, x, torch.sign(x) * torch.expm1(x.abs()))

## Basic blocks

class ResBlock(nn.Module):
    
    def __init__(self, num_features=256, dropout=0):
        super().__init__()
        
        self.stack = nn.Sequential(
            nn.BatchNorm1d(num_features),
            nn.LeakyReLU(),
            nn.Linear(num_features, num_features),
            nn.BatchNorm1d(num_features),
            nn.LeakyReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(num_features, num_features),
        )
    
    def forward(self, x):
        return self.stack(x) + x

    
def DNN(in_features, out_features, hidden_features=256, num_resblocks=5, dropout=0.2):
    return nn.Sequential(
        nn.BatchNorm1d(in_features),
        nn.Linear(in_features, hidden_features),
        *[ResBlock(hidden_features, dropout=dropout) for _ in range(num_resblocks)],
        nn.Linear(hidden_features, out_features)
    )

def MLP(in_features, out_features, hidden_features=128, num_hidden_layers=3):
    return nn.Sequential(
        nn.BatchNorm1d(in_features),
        nn.Linear(in_features, hidden_features),
        *[nn.Linear(hidden_features, hidden_features) for _ in range(num_hidden_layers-1)],
        nn.Linear(hidden_features, out_features)
    )


class LogLayer(nn.Module):
    
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return torch.log(x + _eps)

class LinLogLayer(nn.Module):
    
    def __init__(self):
        super().__init__()
    def forward(self, x):
        logx = torch.log(x + _eps)
        return torch.cat((x, logx), dim=1)

## Autoencoders

class PrescribedWF(nn.Module):
    
    def __init__(self, wf_arr):
        super().__init__()
        self.wf_arr = torch.tensor(wf_arr, dtype=torch.float32).reshape(-1,1)
        self.in_features  = 1
        self.out_features = 1
    
    def forward(self):
        return self.wf_arr
    
    def to(self, device):
        self.wf_arr = self.wf_arr.to(device)
        return super().to(device)
    

class NNWF(nn.Module):
    
    def __init__(self, in_features=bin_size, mom=False, nodes=16):
        super().__init__()
        if mom:
            self.stack = nn.Sequential(
                nn.Linear(1, nodes*nodes),
                nn.Linear(nodes*nodes, 1)
            )
        else:
            self.stack = nn.Sequential(
                nn.Linear(1, nodes),
                ResBlock(num_features=nodes, dropout=0),
                nn.Linear(nodes, 1),
            )
        self.log_bin_mass = torch.linspace(-1, 1, in_features)[:,None]
        self.in_features  = 1
        self.out_features = 1
        
    def forward(self):
        return torch.exp( self.stack(self.log_bin_mass) )
    
    def to(self, device):
        self.log_bin_mass = self.log_bin_mass.to(device)
        return super().to(device)


class SeparateWF(nn.Module):
    
    def __init__(self, nnwf, mask):
        super().__init__()
        self.nnwf = nnwf
        self.mask = torch.tensor(mask, dtype=torch.float32)
        self .in_features = self.mask.shape[1]
        self.out_features = self.mask.shape[1]
    
    def forward(self):
        return self.mask * self.nnwf()
    
    def to(self, device):
        self.mask = self.mask.to(device)
        self.nnwf = self.nnwf.to(device)
        return super().to(device)

    
class LinearEncoder(nn.Module):
    
    def __init__(self, wf_size, in_features=bin_size, prescribedWFs=[], mom=False, r_crit=None):
        super().__init__()
        self. in_features = in_features
        if r_crit is not None:
            self.wfs = nn.ModuleList([ SeparateWF(PrescribedWF(prescribedWFs[i]), mask=CR_mask(r_crit)) if i < len(prescribedWFs)
                                       else SeparateWF(NNWF(in_features=in_features, mom=mom), mask=CR_mask(r_crit))
                                       for i in range(wf_size) ])
        else:
            self.wfs = nn.ModuleList([ PrescribedWF(prescribedWFs[i]) if i < len(prescribedWFs)
                                       else NNWF(in_features=in_features, mom=mom)
                                       for i in range(wf_size) ])
        self.out_features = sum([wf.out_features for wf in self.wfs])
        
    def wf_mat(self):
        return torch.cat([wf() for wf in self.wfs], dim=1)
    
    def forward(self, x):
        return x @ self.wf_mat()
    
    def to(self, device):
        for wf in self.wfs:
            wf = wf.to(device)
        return super().to(device)
    
    
class NonLinearEncoder(nn.Module):
    
    def __init__(self, num_parameters, in_features=bin_size, use_mass=True):
        super().__init__()
        self. in_features = in_features
        self.out_features = num_parameters
        self.use_mass = use_mass
        self.stack = DNN(in_features, num_parameters - (1 if use_mass else 0)),
    
    def forward(self, x):
        xt = torch.log(x + _eps)
        res = self.stack(xt)
        if self.use_mass:
            logQ = torch.log( s_sum(x) )
            res = torch.cat([logQ, res], axis=1)
        return res
        
class VAE_Encoder(nn.Module):
    
    def __init__(self, in_features, latent_features):
        super().__init__()
        hidden_features = 128
        self.in_features = in_features
        self.out_features = latent_features
        self.stack = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Linear(in_features, hidden_features),
            *[ResBlock(hidden_features) for _ in range(5)],
        )
        # self.stack = MLP(in_features, hidden_features, hidden_features=128, num_hidden_layers=3)
        self.mean_layer   = nn.Sequential(
            nn.Linear(hidden_features, latent_features),
            # nn.Dropout(0.25),
        )
        self.logvar_layer = nn.Sequential(
            nn.Linear(hidden_features, latent_features),
            # nn.Dropout(0.25),
        )
        self.sigma_scale = 1
    
    def encode(self, x):
        u = self.stack(x)
        mean, logvar = self.mean_layer(u), self.logvar_layer(u)
        self.kld = 0.5 * torch.mean(s_sum( logvar.exp() + mean*mean - 1 - logvar ))
        return mean, logvar

    def reparameterization(self, mean, logvar):
        epsilon = torch.randn_like(mean).to(mean.device)
        z = mean + torch.exp(logvar / 2) * epsilon * self.sigma_scale
        return z

    def forward(self, x):
        return self.reparameterization(*self.encode(x))

class VAE_WIP2PSD(nn.Module):
    
    def __init__(self, in_features, latent_features=12, out_features=bin_size):
        super().__init__()
        hidden_features = 128
        self.in_features = in_features
        self.latent_features = latent_features
        self.vae_encoder = VAE_Encoder(in_features, latent_features)
        self.decoder = nn.Sequential(
            nn.BatchNorm1d(latent_features),
            nn.Linear(latent_features, hidden_features),
            *[ResBlock(hidden_features) for _ in range(5)],
        )
        self.PSD_layer = nn.Linear(hidden_features, out_features)
        self.WIP_layer = nn.Linear(hidden_features,  in_features)

    def encode(self, wip):
        return self.vae_encoder( torch.log(wip + 1e-30) )
    
    def decode(self, u):
        y = self.decoder(u)
        return self.PSD_layer(y), self.WIP_layer(y)

    def forward(self, wip):
        return self.decode( self.encode(wip) )

class LinearMassNormalizer(nn.Module):
    
    def __init__(self, weight, log_transformed=False):
        super().__init__()
        self.weight = torch.tensor(weight).reshape(-1,1)
        self.log_transformed = log_transformed
    
    def forward(self, z):
        if self.log_transformed:
            z = torch.exp( torch.where(z < 50, z, z*0+50) )
        return z @ self.weight
    
    def to(self, device):
        self.weight = self.weight.to(device)
        return super().to(device)

class Decoder(nn.Module):
    
    def __init__(self, in_features, out_features=bin_size, mass_normalizer=None):
        super().__init__()
        self.stack = DNN(in_features, out_features)
        self.mass_normalizer = mass_normalizer
    
    def forward(self, z, Q=None):
        log_xhat = self.stack(z)
        if Q != None:
            log_xhat_max = torch.max(log_xhat, dim=1, keepdims=True).values
            log_Qhat = torch.log(s_sum(torch.exp(log_xhat - log_xhat_max))) + log_xhat_max
            log_xhat += torch.log(Q + _eps) - log_Qhat
        return log_xhat
    
    def getQ(self, z):
        return self.mass_normalizer(z) if self.mass_normalizer != None else None
    
    def to(self, device):
        if self.mass_normalizer != None:
            self.mass_normalizer = self.mass_normalizer.to(device)
        return super().to(device)

    
class DecoderL(Decoder):
    
    def __init__(self, in_features, linlog=True, norm_input=False, **kwargs):
        if linlog: in_features *= 2
        super().__init__(in_features, **kwargs)
        self.norm_input = norm_input
        self.linlogLayer = LinLogLayer() if linlog else LogLayer()
    
    def forward(self, z):
        Q = self.getQ(z)
        zt = self.linlogLayer(z) if hasattr(self, 'linlogLayer') else torch.log(z + _eps)
        if self.norm_input:
            zt -= torch.log(Q + _eps)
        return super().forward(zt, Q)
    
class DecoderNL(Decoder):
    
    def __init__(self, in_features, input_mass=True, **kwargs):
        super().__init__(in_features - (0 if input_mass else 1), **kwargs)
        self.input_mass = input_mass
    
    def forward(self, z):
        Q = self.getQ(z)
        if not self.input_mass:
            z = z[:,1:]
        return super().forward(z, Q)

class AutoEncoder(nn.Module):
    
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
    
    def forward(self, x):
        return self.decoder( self.encoder(x) )
    
    def to(self, device):
        self.encoder = self.encoder.to(device)
        self.decoder = self.decoder.to(device)
        return super().to(device)

    def loss(self):
        return 0

# new param

class ParamNextNN(nn.Module):
    
    def __init__(self, n_wips, **kwargs):
        super().__init__()
        self.stack = DNN(in_features=n_wips+4, out_features=n_wips, **kwargs)
    
    def forward(self, state):
        pi, th, qv = (state[key][:,None] for key in ['pi', 'th', 'qv'])
        p, T = func_pT(pi, th)
        input = torch.concatenate([
            func_e(p, qv) / func_es(T),
            growth_rate_fact(pi, th),
            supsat_relax_fact(pi, th, qv),
            p / (Rd * T),
            state['WIP'],
        ], axis=1)
        input = (input + _eps).log()
        return self.stack(input).exp()

    def prog_state_with_rate(self, state):
        new_wip = self.forward(state)
        new_state = {'WIP': torch.where(new_wip < 0, 0, new_wip)}
        dQ = new_wip[:,0] - state['WIP'][:,0]
        dQ = torch.where(state['qv'] - dQ < 1e-6, state['qv'] - 1e-6, dQ)
        dQ = torch.where(state['qv'] - dQ > 1e-1, state['qv'] - 1e-1, dQ)
        new_state['qv'] = state['qv'] - dQ
        new_state['th'] = state['th'] + (Lv*dQ) / (cp*state['pi'])
        new_state['pi'] = state['pi']
        return new_state

class ParamNextVAENN(nn.Module):
    
    def __init__(self, vae, **kwargs):
        super().__init__()
        self.vae = vae
        self.stack = DNN(in_features=vae.latent_features+4, out_features=vae.latent_features, **kwargs)
    
    def forward(self, latent, state):
        pi, th, qv = (state[key][:,None] for key in ['pi', 'th', 'qv'])
        p, T = func_pT(pi, th)
        log_transform = lambda x: (x + _eps).log()
        input = torch.concatenate([
            log_transform( func_e(p, qv) / func_es(T)    ),
            log_transform( growth_rate_fact(pi, th)      ),
            log_transform( supsat_relax_fact(pi, th, qv) ),
            log_transform( p / (Rd * T)                  ),
            latent,
        ], axis=1)
        return self.stack(input)

    def prog_state_with_rate(self, state, dt):
        latent = self.vae.encode(state['WIP'])
        new_latent = latent + dt*self.forward(latent, state)
        new_wip = self.vae.decode(new_latent)[1].exp()
        new_state = {'WIP': torch.where(new_wip < 0, 0, new_wip)}
        dQ = new_wip[:,0] - state['WIP'][:,0]
        dQ = torch.where(state['qv'] - dQ < 1e-6, state['qv'] - 1e-6, dQ)
        dQ = torch.where(state['qv'] - dQ > 1e-1, state['qv'] - 1e-1, dQ)
        new_state['qv'] = state['qv'] - dQ
        new_state['th'] = state['th'] + (Lv*dQ) / (cp*state['pi'])
        new_state['pi'] = state['pi']
        return new_state


## Param NN

sgn = ['-', '0', '+']

def get_tiny(y_rate, y_value, rate_factor=1):
    thres = (1e-3 * y_value) / (rate_factor * 3600) 
    return (y_rate.abs() < thres)

def get_stats(y_rate, is_tiny=None):
    is_tiny = y_rate.abs() < 1e-30 if is_tiny is None else is_tiny
    logy_reg = torch.where(is_tiny, torch.nan, y_rate.abs().log())
    mu    =             b_nanmean(logy_reg)
    sigma = torch.sqrt( b_nanmean(logy_reg**2) - mu**2 )
    mu    = torch.where(torch.isfinite(mu)   , mu   , 0)
    sigma = torch.where(torch.isfinite(sigma), sigma, 1)
    return mu.type(torch.float32), sigma.type(torch.float32)

class RateLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.mu    = nn.Parameter(torch.zeros((1, out_features), dtype=torch.float32))
        self.sigma = nn.Parameter(torch.ones ((1, out_features), dtype=torch.float32))
        self.prob_layer, self.value_layer = nn.ModuleDict(), nn.ModuleDict()
        for s in sgn:
            self. prob_layer[s] = nn.Linear(in_features, out_features)
            self.value_layer[s] = nn.Linear(in_features, out_features)
            
    def forward(self, h):
        logq = {s: self. prob_layer[s](h) for s in sgn}
        v    = {s: self.value_layer[s](h) for s in sgn}
        logZ = sum( logq[s].exp() for s in sgn ).log()
        logp = {s: logq[s] - logZ for s in sgn}
        return logp, v

    def value_loss(self, y, p_true, v, print_p=False):
        logy  = (y.abs() + _eps).log()
        loss_0 = torch.mean( p_true['0'] * ( v['0'] - y / (self.mu - 1*self.sigma).exp() )**2 )
        loss_p = torch.mean( p_true['+'] * ( self.mu + self.sigma*v['+'] - logy )**2 )
        loss_m = torch.mean( p_true['-'] * ( self.mu + self.sigma*v['-'] - logy )**2 )
        if print_p:
            print(f'(0): {loss_0:8f}, (+): {loss_p:8f}, (-): {loss_m:8f}')
        return loss_p + loss_m + loss_0

    def get_value(self, logp, v, method='weight'):
        logp_, value = {}, 0
        if method == 'weight':
            logp_ = logp
        elif method == 'max':
            cat = torch.stack([logp['0'], logp['+'], logp['-']], dim=2).argmax(dim=2)
            logp_['0'] = torch.where(cat == 0, 0, -torch.inf)
            logp_['+'] = torch.where(cat == 1, 0, -torch.inf)
            logp_['-'] = torch.where(cat == 2, 0, -torch.inf)
        value += torch.exp( logp_['0'] + self.mu - 1*self.sigma ) * v['0']
        value += torch.exp( logp_['+'] + self.mu + self.sigma*v['+'] )
        value -= torch.exp( logp_['-'] + self.mu + self.sigma*v['-'] )
        return value

    def norm_loss(self, mu, sigma, n):
        n_thres = 100
        # print("self:", self.mu, self.sigma, "target:", mu, sigma)
        sigma2 = (n * sigma**2 + n_thres * self.sigma**2) / (n + n_thres)
        mu2 = (n * mu + n_thres * self.mu) / (n + n_thres)
        sigma_ratio = self.sigma**2 / sigma2
        loss = sigma_ratio - sigma_ratio.log() - 1 + ((self.mu - mu2) / self.sigma)**2
        return (n * loss).sum() / 2

    def initialize_norm(self, y_rate, y_value, rate_factor=1):
        is_tiny = get_tiny(y_rate, y_value, rate_factor)
        self.mu.data, self.sigma.data = get_stats(y_rate, is_tiny)

class PMLogLayer(nn.Module):
    
    def __init__(self, in_features, out_features):
        super().__init__()
        self.mu    = nn.Parameter(torch.zeros((1, out_features), dtype=torch.float32))
        self.sigma = nn.Parameter(torch.ones ((1, out_features), dtype=torch.float32))
        self.stack = nn.Linear(in_features, out_features)
        
    def norm_loss(self, mu, sigma, n0):
        n_thres = 10
        n = torch.where(n0 < 1e-5, 0*n0, n0)
        sigma2 = (n * sigma**2 + n_thres * self.sigma**2) / (n + n_thres) + n * n_thres * ((self.mu - mu) / (n + n_thres))**2
        mu2 = (n * mu + n_thres * self.mu) / (n + n_thres)
        sigma_ratio = self.sigma**2 / sigma2
        loss = sigma_ratio - sigma_ratio.log() - 1 + ((self.mu - mu2) / self.sigma)**2
        return (n * loss).sum() / 2
        
    def normalize(self, y):
        return pmlog(y / (self.mu - 2*self.sigma).exp()) / (4*self.sigma)
    
    def get_value(self, n):
        t = torch.where(torch.abs(n) > 1.2, 1.2 * torch.sign(n), n)
        ret = (self.mu - 2*self.sigma).exp() * pmexp(4*self.sigma * t)
        return torch.where(torch.isfinite(ret), ret, torch.sign(ret)*_max/10)
    
    def forward(self, x):
        return self.stack(x)
        
    def initialize_norm(self, y_rate, y_value, rate_factor=1):
        is_tiny = get_tiny(y_rate, y_value, rate_factor)
        self.mu.data, self.sigma.data = get_stats(y_rate, is_tiny)
    
    def value_loss(self, y, output):
        return F.mse_loss( self.normalize(y), output, reduction='mean' )


def get_mu_sigma(y, mu_ref=-50, sigma_ref=1):
    logy = torch.where( (t:=y.abs()) < 1e-40, torch.nan, t.log() )
    n = 1 - logy.isnan().sum(dim=0) / logy.shape[0]
    mu = torch.where( n > 1e-2, logy.nanmean(dim=0), mu_ref )
    sigma = torch.where( n > 1e-2, (logy.pow(2).nanmean(dim=0) - mu.pow(2)).sqrt(), sigma_ref )
    return mu, sigma, n
    
def level_loss(target, output, n_sigmas=2):
    mu, sigma, _ = get_mu_sigma(target, mu_ref=0, sigma_ref=1)
    level_base_ = (mu - n_sigmas*sigma).exp()
    level_ = lambda x: pmlog(x / level_base_)
    return F.mse_loss(level_(target), level_(output))

def combine_mu_sigma(mu1, sigma1, mu2, sigma2, n1, n2):
    new_var = (n1 * sigma1**2 + n2 * sigma2**2) / (n1 + n2) + n1 * n2 * ((mu1 - mu2) / (n1 + n2))**2
    new_mu  = (n1 * mu1 + n2 * mu2) / (n1 + n2)
    return new_mu, new_var**0.5, n1 + n2

class PMExpLayer(nn.Module):
    
    def __init__(self, features):
        super().__init__()
        # self.initialized = False
        self.mu    = nn.Parameter(torch.zeros(features, dtype=torch.float32))
        self.sigma = nn.Parameter(torch.ones(features, dtype=torch.float32))
    
    def norm_loss(self, target):
        mu, sigma, n = get_mu_sigma(target)
        # if (not self.initialized) and (n > 1e-2).all():
        #     self.mu.data, self.sigma.data = mu.data, sigma.data
        #     self.initialized = True
        mu2, sigma2, _ = combine_mu_sigma(self.mu, self.sigma, mu, sigma, 10, n)
        sigma_ratio = self.sigma**2 / sigma2**2
        loss = sigma_ratio - sigma_ratio.log() - 1 + ((self.mu - mu2) / self.sigma)**2
        return loss.sum() / 2
        
    def normalize(self, y):
        mu, sigma, n = get_mu_sigma(y)
        mu0, sigma0, _ = combine_mu_sigma(mu, sigma, self.mu, self.sigma, n, 1)
        return pmlog(y / (mu0 - 2*sigma0).exp()) / (4*sigma0)
    
    def forward(self, x):
        x = torch.where(x.abs() > 1.25, torch.sign(x) * 1.25, x)
        ret = (self.mu - 2*self.sigma).exp() * pmexp(4*self.sigma * x)
        return torch.where(torch.isfinite(ret), ret, torch.sign(ret)*_max/10)


class DWIPNN(nn.Module):
    
    def __init__(self, n_wips, **kwargs):
        super().__init__()
        self.stack = DNN(in_features=n_wips+4, out_features=n_wips, **kwargs)
        self.pmexp = PMExpLayer(n_wips)
    
    def forward(self, state):
        pi, th, qv = (state[key][:,None] for key in ['pi', 'th', 'qv'])
        p, T = func_pT(pi, th)
        input = torch.concatenate([
            func_e(p, qv) / func_es(T),
            growth_rate_fact(pi, th),
            supsat_relax_fact(pi, th, qv),
            p / (Rd * T),
            state['WIP'],
        ], axis=1)
        input = (input + _eps).log()
        return self.stack(input)

    def get_target_dWIP(self, WIP0, target_WIP):
        target_dWIP = target_WIP - WIP0
        return torch.where( torch.abs(target_dWIP) / WIP0 < 1e-6, 0, target_dWIP )
    
    def loss(self, state0, output, target_WIP):
        target_dWIP = self.get_target_dWIP( state0['WIP'], target_WIP )
        target_output = self.pmexp.normalize(target_dWIP)
        output_dWIP = self.pmexp(output)
        loss_output = F.mse_loss(target_output, output)
        loss_dWIP = level_loss(target_dWIP, output_dWIP)
        loss_norm = self.pmexp.norm_loss(target_dWIP)
        return loss_output, loss_dWIP, loss_norm

    def init_pmexp(self, WIP0, target_WIP):
        target_dWIP = self.get_target_dWIP( WIP0, target_WIP )
        mu, sigma, n = get_mu_sigma(target_dWIP)
        self.pmexp.mu.data, self.pmexp.sigma.data = mu, sigma
        print(mu, sigma, n)

    def prog_state_with_rate(self, state, dt=5):
        WIP, dWIP = state['WIP'], self.pmexp(self.forward(state))
        new_wip = WIP + dWIP*dt
        # new_state = {'WIP': torch.where( new_wip < 0,
        #                             torch.where(WIP <= 0, 0, WIP * torch.exp(dWIP/WIP)),
        #                             torch.where((new_wip > 10*WIP) & (WIP > 0), 10*WIP, new_wip) )}
        new_state = {'WIP': torch.where(new_wip < 0, 0, new_wip)}
        dQ = new_wip[:,0] - state['WIP'][:,0]
        dQ = torch.where(state['qv'] - dQ < 1e-6, state['qv'] - 1e-6, dQ)
        dQ = torch.where(state['qv'] - dQ > 1e-1, state['qv'] - 1e-1, dQ)
        new_state['qv'] = state['qv'] - dQ
        new_state['th'] = state['th'] + (Lv*dQ) / (cp*state['pi'])
        new_state['pi'] = state['pi']
        return new_state

class ParamNN(nn.Module):
    
    def __init__(self, in_features, rate_names, hidden_features=64):
        super().__init__()
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.stack = nn.Sequential(
            LinLogLayer(),
            DNN(self.in_features*2, self.hidden_features, hidden_features=self.hidden_features, num_resblocks=5),
        )
        self.rate_layers = nn.ModuleDict({
            k: PMLogLayer(self.hidden_features, self.in_features)
            for k in rate_names })

    def forward(self, x):
        h = self.stack(x)
        return {k: v(h) for (k, v) in self.rate_layers.items()}
        
    def initialize_norm(self, WIP_rates, WIP, rate_factor):
        for (k, l) in self.rate_layers.items():
            l.initialize_norm(WIP_rates[k], WIP, rate_factor[k])

    def prog_state_with_rate(self, state, layer_output, dt):
        '''
        parameter: state.keys():     pi[n], th[n], qv[n], WIP[n,m]
                   layer_output = self(torch.tensor(n_batch, n_WIPs))
        returns:   new_state.keys(): pi'[n], th'[n], qv'[n], WIP'[n,m], dWIP(dict)
        '''
        Q = state['WIP'][:,0]
        p, T = func_pT(state['pi'], state['th'])
        rho = p / Rd / T
        rate_factors = {
            'diff': Q * growth_rate_fact(state['pi'], state['th']),
            'coal': rho * Q**2,
            # 'spbk': Q,
        }
        rates = { k: rate_factors[k][:,None] * ly.get_value(layer_output[k])
                  for k, ly in self.rate_layers.items() }
        state['sfn11'] = torch.where(rates['diff'][:,0] < 0, 0, rates['diff'][:,0])
        dt_factors = {
            'diff': get_Sint(state, dt)[:,None],
            'coal': dt,
            # 'spbk': dt,
        }

        new_state = {}
        new_state['dWIP'] = {k: rates[k] * dt_factors[k] for k in layer_output.keys()}
        new_wip = state['WIP'] + sum(new_state['dWIP'].values())
        new_state['WIP'] = torch.where(new_wip < 0, 0, new_wip)
        dQ = new_wip[:,0] - state['WIP'][:,0]
        new_state['qv'] = state['qv'] - dQ
        new_state['th'] = state['th'] + (Lv*dQ) / (cp*state['pi'])
        new_state['pi'] = state['pi']
        return new_state
            
    def prog_WIP_thermo(self, state, dt):
        layer_output = self(state['WIP'])
        return self.prog_state_with_rate(state, layer_output, dt)

class ParamNNOld(nn.Module):
    
    def __init__(self, in_features, rate_names, hidden_features=64):
        super().__init__()
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.stack = nn.Sequential(
            LinLogLayer(),
            DNN(self.in_features*2, self.hidden_features, hidden_features=self.hidden_features, num_resblocks=5),
        )
        self.rate_layers = nn.ModuleDict({
            k: RateLayer(self.hidden_features, self.in_features)
            for k in rate_names })

    def forward(self, x):
        h = self.stack(x)
        return {k: v(h) for (k, v) in self.rate_layers.items()}
        
    def initialize_norm(self, WIP_rates, WIP, rate_factor):
        for (k, l) in self.rate_layers.items():
            l.initialize_norm(WIP_rates[k], WIP, rate_factor[k])

    def prog_state_with_rate(self, state, layer_output, dt):
        '''
        parameter: state.keys():     pi[n], th[n], qv[n], WIP[n,m]
                   layer_output = self(torch.tensor(n_batch, n_WIPs))
        returns:   new_state.keys(): pi'[n], th'[n], qv'[n], WIP'[n,m], dWIP(dict)
        '''
        Q = state['WIP'][:,0]
        p, T = func_pT(state['pi'], state['th'])
        rho = p / Rd / T
        rate_factors = {
            'diff': Q * growth_rate_fact(state['pi'], state['th']),
            'coal': rho * Q**2,
            # 'spbk': Q,
        }
        rates = { k: rate_factors[k][:,None] * ly.get_value(*layer_output[k])
                  for k, ly in self.rate_layers.items() }
        state['sfn11'] = torch.where(rates['diff'][:,0] < 0, 0, rates['diff'][:,0])
        dt_factors = {
            'diff': get_Sint(state, dt)[:,None],
            'coal': dt,
            # 'spbk': dt,
        }

        new_state = {}
        new_state['dWIP'] = {k: rates[k] * dt_factors[k] for k in layer_output.keys()}
        new_wip = state['WIP'] + sum(new_state['dWIP'].values())
        new_state['WIP'] = torch.where(new_wip < 0, 0, new_wip)
        dQ = new_wip[:,0] - state['WIP'][:,0]
        new_state['qv'] = state['qv'] - dQ
        new_state['th'] = state['th'] + (Lv*dQ) / (cp*state['pi'])
        new_state['pi'] = state['pi']
        return new_state
            
    def prog_WIP_thermo(self, state, dt):
        layer_output = self(state['WIP'])
        return self.prog_state_with_rate(state, layer_output, dt)
