import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .bin_info import *
from .NNdef import DNN

_eps = 1e-30
s_sum  = lambda a: torch.sum (a, dim=-1, keepdims=True)

class MMPEncoder(nn.Module):

    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def acc_mat_aug(self):
        return torch.zeros(self.in_features, self.out_features+1)
        
    def wf_mat(self, cum=False):
        acc_mat = self.acc_mat_aug()
        acc_mat = acc_mat[:,1:] - (0 if cum else acc_mat[:,:-1])
        return F.relu(acc_mat)
        
    def forward(self, x, cum=False):
        return x @ self.wf_mat(cum)

    def loss(self):
        acc_mat = self.acc_mat_aug()
        acc_mat_diff = acc_mat[:,1:] - acc_mat[:,:-1]
        return F.relu(-acc_mat_diff).sum()

    def adjust_grad(self, factor=1e-1):
        for p in self.parameters():
            p.grad = p.grad * factor


class GeneralMMPEncoder(MMPEncoder):
    
    def __init__(self, out_features=4, in_features=bin_size):
        super().__init__(in_features, out_features)
        x_helper = torch.linspace(0, 1, in_features+1)[:,None]
        mu_initial = torch.linspace(1, 0, out_features+1)[1:-1] + 0.1 * torch.randn(out_features-1) / out_features
        mu_initial = torch.linspace(1, 0, out_features+1)[1:-1] + 0.1 * torch.randn(out_features-1) / out_features
        sigma_initial = (1 / out_features) * (torch.ones(in_features+1, out_features-1) + 0.1 * torch.randn(out_features-1) )
        self.logit_mat = nn.Parameter( -(x_helper - mu_initial)**2 / sigma_initial**2 + 0.5 * torch.randn(in_features+1, out_features-1) )
        self.kl_div = nn.KLDivLoss(log_target=False)

    def prob_mat(self):
        return F.softmax( self.logit_mat, dim=0 )

    def constrain_param(self):
        dev = self.logit_mat.device
        mat = torch.cumsum( self.prob_mat(), dim=0 )
        mat = torch.sort( mat, dim=1 ).values
        prob_target = torch.diff( mat, dim=0, prepend=torch.zeros(1, mat.shape[1], device=dev) )
        with torch.no_grad():
            self.logit_mat.copy_((prob_target + 1e-30).log())
    
    def acc_mat_aug(self):
        self.constrain_param()
        dev = self.logit_mat.device
        mat = torch.concatenate( [ torch.zeros(self.in_features+1, 1, device=dev),
                                   torch.cumsum( self.prob_mat(), dim=0),
                                   torch.ones (self.in_features+1, 1, device=dev)],
                                  dim=1 )
        return mat[:-1,:]
    
    def loss(self):
        dev = self.logit_mat.device
        prob_mat = self.prob_mat()
        entropy_loss = self.kl_div(prob_mat*0-np.log(self.in_features), prob_mat)
        
        x_helper = torch.linspace(0, 1, self.in_features+1, device=dev)[:,None]
        Ex = lambda x: torch.sum(x * prob_mat, dim=0, keepdim=True)
        mu = Ex(x_helper)
        sigma2 = Ex((x_helper - mu)**2) + (0.5 / self.out_features) ** 2
        logit_norm_construct = (F.softmax( - (x_helper - mu)**2 / (2*sigma2) , dim=0 ) + 1e-30).log()
        kl_norm_loss = self.kl_div(logit_norm_construct, prob_mat)
        
        return entropy_loss + 10*kl_norm_loss + super().loss()

        
    
nonz = lambda t: torch.where(t.abs() > 1e-6, t, torch.where(t.sign() < 0, -1e-6, 1e-6))
exp_ = lambda t: torch.where(t > 30, 30, t).exp()

class MomentMMPEncoder(MMPEncoder):
    
    def __init__(self, in_features=bin_size, out_features=4, dlogm=np.log(2), same_mom=False, fix_sep=None):
        mom_distr = [out_features] if type(out_features) is int else list(out_features)
        out_features = sum(mom_distr)
        super().__init__(in_features, out_features)
        sep_index = np.cumsum([0] + mom_distr)
        index = np.arange(out_features + 1)
        is_sep = np.zeros(out_features + 1, dtype=np.bool_); is_sep[sep_index] = True
        
        self.dlogm = dlogm
        self.register_buffer('x_h', torch.arange(in_features + 1) * dlogm)
        self.num_sections = sep_index.shape[0] - 1
        self.x_min_index = np.array([ index[(index <= i) & is_sep][-1] for i in range(len(is_sep)) ])
        self.x_max_index = np.array([ index[(index >= i) & is_sep][ 0] for i in range(len(is_sep)) ])
        self.register_buffer('is_sep', torch.tensor(is_sep))
        self.register_buffer('mom_distr', torch.tensor(mom_distr))
        self.same_mom = same_mom
        if fix_sep is not None:
            self.register_buffer('fix_sep', torch.tensor(fix_sep))
        else:
            self.fix_sep = None
        self.logit_arr = nn.Parameter( 1e-1 * torch.randn(out_features, dtype=torch.float32) )
        self.is_constrain = False
    
    def get_int_acc_func(self, alpha, x_min, x_max, x_left, x_right):
        def exp_form_posi(alpha, x_min, x_max, x0, x1):
            slope = ( exp_( -alpha * (x_max - x1)) - exp_( -alpha * (x_max - x0)) ) / nonz(alpha)
            integral = ( slope - ( exp_( -alpha * (x_max - x_min)) ) * (x1 - x0) ) / nonz( 1 - exp_( -alpha * (x_max - x_min)) )
            return integral
        def exp_form_nega(alpha, x_min, x_max, x0, x1):
            slope = ( exp_( alpha * (x1 - x_min)) - exp_( alpha * (x0 - x_min)) ) / nonz(alpha)
            integral = ( slope - (x1 - x0) ) / nonz( exp_(alpha * (x_max - x_min)) - 1 )
            return integral
        def quad_form(alpha, x_min, x_max, x0, x1):
            xm, xd = (x1 + x0) / 2, nonz(x_max - x_min)
            integral = (xm - x_min) / xd
            integral += alpha / (2 * xd) * ( (x1**2 + x0*x1 + x0**2) / 3 - xm * (x_max + x_min) + x_max * x_min)
            return (x1 - x0) * integral
        bound = lambda x: torch.maximum(x_left, torch.minimum(x_right, x))
        x0, x1 = bound(x_min), bound(x_max)
        integral  = torch.where( x_right > x1, x_right - x1, 0)  
        integral += torch.where( x_max - x_min < 1e-3, 0,
                                 torch.where( alpha.abs() * (x_max - x_min) < 1e-1,
                                              quad_form(alpha, x_min, x_max, x0, x1),
                                              torch.where( alpha > 0,
                                                           exp_form_posi(alpha, x_min, x_max, x0, x1),
                                                           exp_form_nega(alpha, x_min, x_max, x0, x1)  )))
        return integral / self.dlogm

    def get_x_param(self):
        aug_x_norm = torch.cat([ torch.tensor([0]).to(self.logit_arr.device), F.softmax(self.logit_arr, dim=0) ])
        return self.x_h[0] + torch.cumsum(aug_x_norm, dim=0) * (self.x_h[-1] - self.x_h[0])
    
    def get_mom_info(self):
        x_param = self.get_x_param()
        x_min, x_max = x_param[self.x_min_index], x_param[self.x_max_index]
        dx = nonz(x_max - x_min)
        alpha = torch.where(self.is_sep, 0,
                            12 / torch.pi / dx * torch.tan( torch.pi * ( (x_param - x_min) / dx - 0.5) ))
        return alpha, x_min, x_max
    
    def constrain_param(self):
        def set_logit(val):
            with torch.no_grad():
                self.logit_arr.copy_(val)
        if self.fix_sep is not None:
            section_width_target = torch.diff(self.fix_sep, prepend=self.x_h[:1], append=self.x_h[-1:]) / (self.x_h[-1] - self.x_h[0])
            exp_logit = torch.cumsum(torch.cat([torch.zeros(1, device=self.logit_arr.device), self.logit_arr.exp()], dim=0), dim=0)
            exp_logit = exp_logit / exp_logit[-1]
            section_width_now = torch.diff(exp_logit[self.is_sep], dim=0)
            factor_add = section_width_target.log() - section_width_now.log()
            set_logit( self.logit_arr + torch.repeat_interleave(factor_add, repeats=self.mom_distr) )
        if self.same_mom:
            exp_logit = self.logit_arr.exp().reshape(self.num_sections, -1)
            Z = exp_logit.sum(axis=1, keepdim=True)
            alpha, x_min, x_max = self.get_mom_info()
            alpha_reshape = alpha[:-1].reshape(self.num_sections, -1)[:,1:]
            alpha_mean = alpha_reshape.mean(axis=0, keepdim=False)
            dx = (x_max[self.is_sep][1:] - x_min[self.is_sep][:-1])[:,None]
            exp_logit_acc = Z * (0.5 + torch.atan(alpha_mean * dx * torch.pi / 12) / torch.pi)
            exp_logit_target = torch.diff(exp_logit_acc, axis = 1,
                                          prepend = torch.zeros(self.num_sections, 1, device=alpha.device),
                                          append = Z)
            set_logit( exp_logit_target.log().flatten() )

    def acc_mat_aug(self):
        if self.is_constrain: self.constrain_param()
        alpha, x_min, x_max = self.get_mom_info()
        x_left, x_right = self.x_h[:-1][:,None], self.x_h[1:][:,None]
        return self.get_int_acc_func(alpha, x_min, x_max, x_left, x_right).flip(dims=(-1,))

    def loss(self):
        return (self.logit_arr ** 2).mean()

    def get_mat_conv_info(self, r_0=2e-6):
        is_sep = self.is_sep
        alpha, x_min, x_max = self.get_mom_info()
        r_0, rho_water = 2e-6, 1e3
        m_0 = rho_water * 4/3 * np.pi * r_0**3
        m_0 *= np.exp(- self.dlogm / 2)
        m_min, m_max = m_0 * x_min.exp(), m_0 * x_max.exp()
        crop = lambda t: t.flip(dims=(-1,))[1:]
        return crop(m_min), crop(m_max), crop(alpha), crop(is_sep)
    
    def mat_mmwp2mom(self):
        m_min, m_max, alpha, is_sep = self.get_mat_conv_info()
        mat1 = torch.zeros(self.out_features, self.out_features)
        j = 0
        for i in range(self.out_features):
            mat1[j:i+1,i] = 1
            if is_sep[i]: j = i + 1
        mat2 = torch.zeros(self.out_features, self.out_features)
        j = 0
        for i in range(self.out_features-1, -1, -1):
            if is_sep[i]:
                j = i
                mat2[i,i] = 1
            else:
                mat2[i,i] = m_max[i]**alpha[i] - m_min[i]**alpha[i]
                mat2[j,i] = m_min[i]**alpha[i]
        return (mat1 @ mat2).clone().detach().to(self.logit_arr.device)
    
    def mat_mom2mmwp(self):
        m_min, m_max, alpha, is_sep = self.get_mat_conv_info()
        mat3 = torch.zeros(self.out_features, self.out_features)
        j = 0
        for i in range(self.out_features):
            mat3[j,i] = -1
            if is_sep[i]: j = i + 1
            mat3[i,i] = 1
        mat4 = torch.zeros(self.out_features, self.out_features)
        j = 0
        for i in range(self.out_features-1, -1, -1):
            if is_sep[i]:
                j = i
                mat4[i,i] = 1
            else:
                mat4[i,i] = 1 / (m_max[i]**alpha[i] - m_min[i]**alpha[i])
                mat4[j,i] = - m_min[i]**alpha[i] * mat4[i,i]
        return (mat4 @ mat3).clone().detach().to(self.logit_arr.device)

class FixedMomentMMPEncoder(MomentMMPEncoder):
    
    def __init__(self, in_features=bin_size, out_features=4, dlogm=np.log(2), mom_order=[], fix_sep=None):
        super().__init__(in_features, out_features, dlogm, same_mom=False, fix_sep=fix_sep)
        self.register_buffer('mom_order', torch.tensor(mom_order))

    def loss(self):
        alpha, _, _ = self.get_mom_info()
        return 1e9 * ((alpha - self.mom_order) ** 2).sum()


class MassSeparationDecoder(nn.Module):
        
    def __init__(self, in_features, out_features=33, decoder=None):
        super().__init__()
        self.stack = decoder if decoder is not None else DNN(in_features, out_features)
        self.loss = 0
    
    def forward(self, z):
        model_input = torch.log(F.relu(z) + _eps).reshape(-1, z.shape[-1])
        model_output = self.stack( model_input ).reshape(*z.shape[:-1], -1)
        self.loss = 0
        self.loss = torch.mean(model_output ** 2)
        log_xhat = 40 * (F.sigmoid( model_output ) - 1)
        return log_xhat

Lb_factor = 1e-1
Lm_factor = 1

bin_thres = 1e-10
N_thres = 1e3
Q_thres = 1e-5
Z_thres = 1e-16

level = lambda x, x0: torch.sign(x) * torch.log1p(torch.abs(x) / x0)
log_bin_mass = lambda: np.log(2) * ( torch.arange(bin_size) - bin_size/2 )
bin_mass     = lambda: torch.exp(log_bin_mass())

def spectral_losses(x, log_xhat, thres):
    xhat = exp_(log_xhat)
    X, Xhat = s_sum(x), s_sum(xhat)
    lX, lXhat = level(X, thres), level(Xhat, thres)
    mag_loss = F.mse_loss( lX, lXhat )
    min_lX = torch.minimum(lX, lXhat)
    KLD_loss_batch = torch.where(min_lX < _eps, 0, F.kl_div( log_xhat - (Xhat + _eps).log(), x / (X + _eps) ))
    KLD_loss = (lX * KLD_loss_batch).sum() / (lX.sum() + _eps)
    return mag_loss, KLD_loss

_norm = lambda x: x #/ x.sum(dim=-1, keepdim=True)
def bin_loss(x, log_xhat):
    bin_thres = 1e-10 * (0.5 ** torch.arange(x.shape[-1], device=x.device))
    # bin_thres = 1e-10 * (0.5 ** (5/3 * torch.arange(x.shape[-1], device=x.device)))
    xhat = exp_(log_xhat)
    l1 = level(_norm(x), bin_thres)
    l2 = level(_norm(xhat), bin_thres)
    return F.mse_loss( l1, l2 )

def spectral_loss(x, log_xhat, thres):
    mag_loss, KLD_loss = spectral_losses(x, log_xhat, thres)
    return Lm_factor * mag_loss + KLD_loss

def ae_loss_function(x, log_xhat, wf_mat=None):
    bm, lbm = bin_mass().to(x.device), log_bin_mass().to(log_xhat.device)
    s_loss  = spectral_loss( x / bm, log_xhat - lbm, N_thres )
    s_loss += spectral_loss( x     , log_xhat      , Q_thres )
    s_loss += spectral_loss( x * bm, log_xhat + lbm, Z_thres )
    if wf_mat is not None:
        nwi_hat = log_xhat.exp() @ wf_mat
        nwi = x @ wf_mat
        norm_ = lambda t: torch.log1p( t / t.sum(dim=-1, keepdim=True) / 1e-3 )
        s_loss += F.mse_loss( norm_(nwi), norm_(nwi_hat) )
    return 10*s_loss + Lb_factor * bin_loss( x, log_xhat )

class AutoEncoder(nn.Module):
    
    def __init__(self, scheme='mmp', n=4):
        super().__init__()
        if   scheme == 'mmp':
            self.encoder = GeneralMMPEncoder(out_features=n)
        elif scheme == 'mom':
            self.encoder = MomentMMPEncoder(out_features=n)
        elif scheme == 'cr' and n in [2, 4, 6]:
            mom_order_dict = {2: [0, 0, 0],
                              4: [0, -1, 0, -1, 0],
                              6: [0, -1, 1, 0, -1, 1, 0]}
            self.encoder = FixedMomentMMPEncoder(out_features=[n//2,n//2], mom_order=mom_order_dict[n], fix_sep=[11.5*np.log(2)])
        else:
            raise Exception('Undefined scheme')
        self.decoder = MassSeparationDecoder(in_features=n)

    def encode(self, x):
        return self.encoder(x)
    
    def decode(self, z, tune_output=True):
        log_xhat = self.decoder(z)
        if tune_output:
            nwi_recons = self.encode( log_xhat.exp() )
            log_nwi_ratio = (z / nwi_recons + 1e-30).log()
            update_factor = log_nwi_ratio @ self.encoder.wf_mat().T
            log_xhat += update_factor
        
        Q = s_sum(z)
        log_xhat_max = torch.max(log_xhat, dim=-1, keepdims=True).values
        log_Qhat = torch.log(s_sum(exp_(log_xhat - log_xhat_max))) + log_xhat_max
        log_xhat += torch.log(Q + _eps) - log_Qhat
        # if torch.any(log_xhat > 30):
        #     index = torch.any(log_xhat > 30, dim=-1)
        #     # print(self.stack( model_input ).reshape(*z.shape[:-1], -1), log_xhat[index], log_Qhat[index])
        #     # raise ValueError('too large log_xhat')
        log_xhat = torch.where(log_xhat > 10, 10, log_xhat)
        return log_xhat

    def forward(self, x, tune_output=True):
        return self.decode( self.encode(x), tune_output=tune_output )
        
    def loss(self):
        return self.encoder.loss() + self.decoder.loss
