import torch
import torch.nn as nn

from tmpc.utils import device
from tmpc.algorithms.buffers import MultiHeadRolloutBuffer
from tmpc.models.multihead_actor_critic import MultiHeadActorCritic


class MultiHead_CA_PPO:
    def __init__(self, state_dim, action_dim, num_centralized_actions,
                 lr_actor = 0.0003, lr_critic = 0.001 , gamma = 0.80,
                 K_epochs = 50, eps_clip = 0.2,
                 action_std_init=0.6, policy_class=None, policy_kwargs=None):
        # policy_class: the actor-critic network (default MultiHeadActorCritic). It must provide act / evaluate /
        # critic / set_action_std, and may provide param_groups(lr_actor, lr_critic) for its optimizer groups.
        policy_class = policy_class or MultiHeadActorCritic
        policy_kwargs = policy_kwargs or {}
        
        self.num_centralized_actions = num_centralized_actions
        self.action_std = action_std_init
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        
        self.buffer_dict = {}
        for i in range(self.num_centralized_actions):
            self.buffer_dict[f'action_{i+1}'] = MultiHeadRolloutBuffer()
        

        self.policy = policy_class(state_dim, action_dim, action_std_init, **policy_kwargs).to(device)
        if hasattr(self.policy, 'param_groups'):
            self.optimizer = torch.optim.Adam(self.policy.param_groups(lr_actor, lr_critic))
        else:
            self.optimizer = torch.optim.Adam([
                        {'params': list(self.policy.backbone.parameters()) + 
                                   list(self.policy.top_level_action_features.parameters()) + 
                                   list(self.policy.valve_level_features.parameters()), 'lr': lr_actor},
                        {'params': self.policy.critic.parameters(), 'lr': lr_critic}
                    ])

        self.policy_old = policy_class(state_dim, action_dim, action_std_init, **policy_kwargs).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        self.MseLoss = nn.MSELoss()
        
        self.next_state = None

    def set_action_std(self, new_action_std):
        self.action_std = new_action_std
        self.policy.set_action_std(new_action_std)
        self.policy_old.set_action_std(new_action_std)

    def decay_action_std(self, action_std_decay_rate, min_action_std):
        print("--------------------------------------------------------------------------------------------")
        self.action_std = self.action_std - action_std_decay_rate
        self.action_std = round(self.action_std, 4)
        if (self.action_std <= min_action_std):
            self.action_std = min_action_std
            print("setting actor output action_std to min_action_std : ", self.action_std)
        else:
            print("setting actor output action_std to : ", self.action_std)
        self.set_action_std(self.action_std)
        print("--------------------------------------------------------------------------------------------")

    def select_action(self, states, return_imp_wts = False):

        with torch.no_grad():
            states = torch.FloatTensor(states).to(device)
            
            if return_imp_wts:
                top_level_actions, valve_level_actions, top_level_actions_logprobs, valve_level_actions_logprobs, state_vals, imp_wts = self.policy_old.act(states, return_imp_wts = True)
            else:
                top_level_actions, valve_level_actions, top_level_actions_logprobs, valve_level_actions_logprobs, state_vals = self.policy_old.act(states, return_imp_wts = False)
            
            if self.num_centralized_actions == 1:
                states, state_vals = states.unsqueeze(0), state_vals.unsqueeze(0)
                top_level_actions, valve_level_actions = top_level_actions.unsqueeze(0), valve_level_actions.unsqueeze(0)
                top_level_actions_logprobs, valve_level_actions_logprobs = top_level_actions_logprobs.unsqueeze(0), valve_level_actions_logprobs.unsqueeze(0)
    
            for i, state, top_level_action, top_level_action_logprob, valve_level_action, valve_level_action_logprob, state_val in \
                                                                    zip(range(self.num_centralized_actions), states,
                                                                    top_level_actions, top_level_actions_logprobs,
                                                                    valve_level_actions, valve_level_actions_logprobs,
                                                                    state_vals):
                self.buffer_dict[f'action_{i+1}'].states.append(state)
                self.buffer_dict[f'action_{i+1}'].actions['top-level'].append(top_level_action)
                self.buffer_dict[f'action_{i+1}'].logprobs['top-level'].append(top_level_action_logprob)
                self.buffer_dict[f'action_{i+1}'].actions['valve-level'].append(valve_level_action)
                self.buffer_dict[f'action_{i+1}'].logprobs['valve-level'].append(valve_level_action_logprob)
                self.buffer_dict[f'action_{i+1}'].state_values.append(state_val)
            if return_imp_wts:
                return top_level_actions.detach().cpu().numpy(), valve_level_actions.detach().cpu().numpy(), imp_wts.detach().cpu().numpy()   
            else:
                return top_level_actions.detach().cpu().numpy(), valve_level_actions.detach().cpu().numpy()

    def prepare_update_data(self,):
        
        # torchify and move next_state data to device for update
        next_state = torch.FloatTensor(self.next_state).to(device)
        # calculate next state value
        with torch.no_grad():
            next_state_value = self.policy_old.critic(next_state).detach()
        
        # for each action buffer we now do the following
        mc_returns, discounted_reward, old_states, old_state_values, advantages = {}, {}, {}, {}, {}
        old_top_level_actions, old_top_level_logprobs, old_valve_level_actions, old_valve_level_logprobs = {}, {}, {}, {}
        
        for i in range(self.num_centralized_actions):
            mc_returns[f'action_{i+1}'] = []
            discounted_reward[f'action_{i+1}'] = next_state_value[i]
            
            for reward, is_terminal in zip(reversed(self.buffer_dict[f'action_{i+1}'].rewards), reversed(self.buffer_dict[f'action_{i+1}'].is_terminals)):
                if is_terminal:
                    discounted_reward[f'action_{i+1}'] = 0
                discounted_reward[f'action_{i+1}'] = reward + (self.gamma * discounted_reward[f'action_{i+1}'])
                mc_returns[f'action_{i+1}'].insert(0, discounted_reward[f'action_{i+1}'])
                
            # Normalizing the mc_returns
            mc_returns[f'action_{i+1}'] = torch.tensor(mc_returns[f'action_{i+1}'], dtype=torch.float32).to(device)
            mc_returns[f'action_{i+1}'] = (mc_returns[f'action_{i+1}'] - mc_returns[f'action_{i+1}'].mean()) / (mc_returns[f'action_{i+1}'].std() + 1e-7)
        
            # convert list to tensor
            old_states[f'action_{i+1}'] = torch.squeeze(torch.stack(self.buffer_dict[f'action_{i+1}'].states, dim=0)).detach().to(device)
            old_top_level_actions[f'action_{i+1}'] = torch.squeeze(torch.stack(self.buffer_dict[f'action_{i+1}'].actions['top-level'], dim=0)).detach().to(device)
            old_top_level_logprobs[f'action_{i+1}'] = torch.squeeze(torch.stack(self.buffer_dict[f'action_{i+1}'].logprobs['top-level'], dim=0)).detach().to(device)
            old_valve_level_actions[f'action_{i+1}'] = torch.squeeze(torch.stack(self.buffer_dict[f'action_{i+1}'].actions['valve-level'], dim=0)).detach().to(device)
            old_valve_level_logprobs[f'action_{i+1}'] = torch.squeeze(torch.stack(self.buffer_dict[f'action_{i+1}'].logprobs['valve-level'], dim=0)).detach().to(device)
            old_state_values[f'action_{i+1}'] = torch.squeeze(torch.stack(self.buffer_dict[f'action_{i+1}'].state_values, dim=0)).detach().to(device)
            
            # calculate advantages
            advantages[f'action_{i+1}'] = mc_returns[f'action_{i+1}'].detach() - old_state_values[f'action_{i+1}'].detach()
            
        # now collect all the necessary variables in to their single counterparts by stacking them
        # and moving them to the device
        advantages = torch.cat([advantages[f'action_{i+1}'] for i in range(self.num_centralized_actions)], dim=0).to(device)
        mc_returns = torch.cat([mc_returns[f'action_{i+1}'] for i in range(self.num_centralized_actions)], dim=0).to(device)
        old_states = torch.cat([old_states[f'action_{i+1}'] for i in range(self.num_centralized_actions)], dim=0).to(device)
        old_top_level_actions = torch.cat([old_top_level_actions[f'action_{i+1}'] for i in range(self.num_centralized_actions)], dim=0).to(device)
        old_top_level_logprobs = torch.cat([old_top_level_logprobs[f'action_{i+1}'] for i in range(self.num_centralized_actions)], dim=0).to(device)
        old_valve_level_actions = torch.cat([old_valve_level_actions[f'action_{i+1}'] for i in range(self.num_centralized_actions)], dim=0).to(device)
        old_valve_level_logprobs = torch.cat([old_valve_level_logprobs[f'action_{i+1}'] for i in range(self.num_centralized_actions)], dim=0).to(device)
        old_state_values = torch.cat([old_state_values[f'action_{i+1}'] for i in range(self.num_centralized_actions)], dim=0).to(device)
        
        # now we have all the data we need to update the policy
        # return the variables to the update method
        return mc_returns, discounted_reward, old_states, old_top_level_actions, old_top_level_logprobs, \
            old_valve_level_actions, old_valve_level_logprobs, old_state_values, advantages
            

    def update(self):
        
        # Monte Carlo estimate of returns
        mc_returns, discounted_reward, old_states, old_top_level_actions, old_top_level_logprobs, \
            old_valve_level_actions, old_valve_level_logprobs, old_state_values, advantages = self.prepare_update_data()      

        # Optimize policy for K epochs
        for _ in range(self.K_epochs):

            # Shuffle the data
            indices = torch.randperm(old_states.size(0))
            old_states = old_states[indices]
            old_top_level_actions = old_top_level_actions[indices]
            old_top_level_logprobs = old_top_level_logprobs[indices]
            old_valve_level_actions = old_valve_level_actions[indices]
            old_valve_level_logprobs = old_valve_level_logprobs[indices]
            advantages = advantages[indices]
            mc_returns = mc_returns[indices]

            # Split the data into minibatches
            minibatch_size = 32
            num_minibatches = old_states.size(0) // minibatch_size
            for i in range(num_minibatches):
                start = i * minibatch_size
                end = (i + 1) * minibatch_size

                # Get the minibatch data
                minibatch_old_states = old_states[start:end]
                minibatch_old_top_level_actions = old_top_level_actions[start:end]
                minibatch_old_top_level_logprobs = old_top_level_logprobs[start:end]
                minibatch_old_valve_level_actions = old_valve_level_actions[start:end]
                minibatch_old_valve_level_logprobs = old_valve_level_logprobs[start:end]
                minibatch_advantages = advantages[start:end]
                minibatch_mc_returns = mc_returns[start:end]

                # Evaluating old actions and values
                logprobs, state_values, dist_entropy = self.policy.evaluate(minibatch_old_states, {'top-level': minibatch_old_top_level_actions,
                                                                                                   'valve-level': minibatch_old_valve_level_actions})

                # match state_values tensor dimensions with mc_returns tensor
                state_values = torch.squeeze(state_values)

                # Finding the ratio (pi_theta / pi_theta__old)
                ratios = torch.exp(logprobs - minibatch_old_top_level_logprobs.detach() - minibatch_old_valve_level_logprobs.detach())

                # Finding Surrogate Loss  
                surr1 = ratios * minibatch_advantages
                surr2 = torch.clamp(ratios, 1-self.eps_clip, 1+self.eps_clip) * minibatch_advantages

                # final loss of clipped objective PPO
                loss = -torch.min(surr1, surr2) + 0.5 * self.MseLoss(state_values, minibatch_mc_returns) - 0.01 * dist_entropy

                # take gradient step
                self.optimizer.zero_grad()
                loss.mean().backward()
                self.optimizer.step()
            
        # Copy new weights into old policy
        self.policy_old.load_state_dict(self.policy.state_dict())

        # clear buffer
        for i in range(self.num_centralized_actions):
            self.buffer_dict[f'action_{i+1}'].clear()
        
        # return loss for tensorboard logging
        return loss.mean().detach().cpu().numpy()
    
    def save(self, checkpoint_path):
        torch.save(self.policy_old.state_dict(), checkpoint_path)
   
    def load(self, checkpoint_path):
        self.policy_old.load_state_dict(torch.load(checkpoint_path, map_location=lambda storage, loc: storage, weights_only=True))
        self.policy.load_state_dict(torch.load(checkpoint_path, map_location=lambda storage, loc: storage, weights_only=True))
