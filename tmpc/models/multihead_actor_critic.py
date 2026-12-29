import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import MultivariateNormal, Dirichlet

from tmpc.utils import device


class MultiHeadActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, action_std_init):
        super(MultiHeadActorCritic, self).__init__()

        self.action_dim = action_dim
        self.action_var = torch.full((self.action_dim['top-level'],), action_std_init * action_std_init).to(device)
        
        # actor
        self.backbone = nn.Sequential(
                        nn.Linear(state_dim, 64),
                        nn.Tanh(),
                        nn.Linear(64, 64),
                        nn.Tanh()
                    )
        self.top_level_action_features = nn.Linear(64, self.action_dim['top-level'])
        self.top_level_actions = nn.Tanh()
        self.valve_level_features = nn.Linear(64, self.action_dim['valve-level'])
        self.valve_level_actions = nn.Softmax(dim=-1)

        # critic
        self.critic = nn.Sequential(
                        nn.Linear(state_dim, 64),
                        nn.Tanh(),
                        nn.Linear(64, 64),
                        nn.Tanh(),
                        nn.Linear(64, 1)
                    )
        
    def set_action_std(self, new_action_std):
        self.action_var = torch.full((self.action_dim['top-level'],), new_action_std * new_action_std).to(device)

    def forward(self):
        raise NotImplementedError
    
    def act(self, state, return_imp_wts = False):
              
        x = self.backbone(state)
        
        # top level actions
        top_level_actions_mean = self.top_level_actions(self.top_level_action_features(x))
        top_level_cov_mat = torch.diag(self.action_var)
        top_level_dist = MultivariateNormal(top_level_actions_mean, top_level_cov_mat)
        top_level_actions = top_level_dist.sample()
        top_level_actions_logprob = top_level_dist.log_prob(top_level_actions)
        
        # valve level actions
        valve_level_features = self.valve_level_features(x)
        valve_concentration = F.softplus(valve_level_features) + 1e-3  # ensures positivity  #pylint: disable=E1102
        valve_level_dist = Dirichlet(valve_concentration)
    
        # valve_level_actions_mean = self.valve_level_actions(valve_level_features)
        # valve_level_action_length = valve_level_actions_mean.shape[1]
        # valve_level_cov_mat = torch.diag(0.001*torch.ones(valve_level_action_length)).to(device)
        # valve_level_dist = MultivariateNormal(valve_level_actions_mean, valve_level_cov_mat)
        valve_level_actions = valve_level_dist.sample()
        valve_level_actions_logprob = valve_level_dist.log_prob(valve_level_actions)
        
        state_val = self.critic(state)
        
        if return_imp_wts:
            # calculate importance weights for the actions
            imp_wts = self.calculate_experience_weight_ls(top_level_actions, top_level_actions_mean, top_level_dist, action_type = 'top-level')
            
            return top_level_actions.detach(), valve_level_actions.detach(), top_level_actions_logprob.detach(), \
                valve_level_actions_logprob.detach(), state_val.detach(), imp_wts.detach()
        else:
             return top_level_actions.detach(), valve_level_actions.detach(), top_level_actions_logprob.detach(), \
                valve_level_actions_logprob.detach(), state_val.detach()
                
    def calculate_experience_weight_ls(self, actions, actions_mean, action_dist, action_type = 'top-level'):
        
        if action_type == 'top-level':
            
            low = torch.ones(self.action_dim['top-level']).to(device) * -1
            low = low.unsqueeze(0).expand_as(actions_mean)
            high = torch.ones(self.action_dim['top-level']).to(device)
            high = high.unsqueeze(0).expand_as(actions_mean)
            dist_to_low = torch.abs(actions_mean - low)
            dist_to_high = torch.abs(actions_mean - high)
            a_boundary = torch.where(dist_to_low > dist_to_high, low, high)
            
            # calculate l(s_t) = log π*(a*_t | s_t) - min_a log π*(a | s_t)
            imp_wts = action_dist.log_prob(actions) - action_dist.log_prob(a_boundary)
            
            return imp_wts
        
        else:
            raise NotImplementedError("Importance weight calculation for valve level actions not implemented.")

    def evaluate(self, state, action):
            
        x = self.backbone(state)
        
        # top level actions
        top_level_action_mean = self.top_level_actions(self.top_level_action_features(x))
        top_level_action_var = self.action_var.expand_as(top_level_action_mean)
        top_level_cov_mat = torch.diag_embed(top_level_action_var).to(device)
        top_level_dist = MultivariateNormal(top_level_action_mean, top_level_cov_mat)
         
        # valve level actions
        valve_level_features = self.valve_level_features(x)
        valve_concentration = F.softplus(valve_level_features) + 1e-3  # ensures positivity  #pylint: disable=E1102
        valve_level_dist = Dirichlet(valve_concentration)
        
        top_level_action_logprobs = top_level_dist.log_prob(action['top-level'])
        valve_level_action_logprobs = valve_level_dist.log_prob(action['valve-level'])
        action_logprobs = top_level_action_logprobs + valve_level_action_logprobs
        dist_entropy = top_level_dist.entropy() + valve_level_dist.entropy()    
        
        state_values = self.critic(state)
        
        return action_logprobs, state_values, dist_entropy

    def mean_action(self, state):
        """Greedy action: Gaussian mean for the top level, Dirichlet mean for the valves (same concentration as act)."""
        x = self.backbone(state)
        concentration = F.softplus(self.valve_level_features(x)) + 1e-3
        return self.top_level_actions(self.top_level_action_features(x)), concentration / concentration.sum(-1, keepdim=True)
