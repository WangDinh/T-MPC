# rollout buffers: RolloutBuffer for CA_PPO, MultiHeadRolloutBuffer for MultiHead_CA_PPO


class RolloutBuffer:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.state_values = []
        self.is_terminals = []
    
    def clear(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.state_values[:]
        del self.is_terminals[:]
        
    def append_batch(self, states, actions, action_logprobs, states_vals):
        for state, action, action_logprob, state_val in zip(states, actions, action_logprobs, states_vals):
            self.states.append(state)
            self.actions.append(action)
            self.logprobs.append(action_logprob)
            self.state_values.append(state_val)


class MultiHeadRolloutBuffer:
    def __init__(self,):

        self.actions = {'top-level':[], 'valve-level':[]}
        self.logprobs = {'top-level':[], 'valve-level':[]}
        self.states = []
        self.rewards = []
        self.state_values = []
        self.is_terminals = []
    
    def clear(self):
        del self.actions['top-level'][:]
        del self.actions['valve-level'][:]
        del self.logprobs['top-level'][:]
        del self.logprobs['valve-level'][:]
        del self.states[:]
        del self.rewards[:]
        del self.state_values[:]
        del self.is_terminals[:]
        
    def append_batch(self, states, actions, action_logprobs, states_vals):

        for state, top_level_action, top_level_action_logprob, valve_level_action, valve_level_action_logprob, state_val in \
                        zip(states, actions['top-level'], action_logprobs['top-level'], actions['valve-level'], action_logprobs['valve-level'],states_vals):
            
            self.states.append(state)
            self.actions['top-level'].append(top_level_action)
            self.logprobs['top-level'].append(top_level_action_logprob)
            self.actions['valve-level'].append(valve_level_action)
            self.logprobs['valve-level'].append(valve_level_action_logprob)
            self.state_values.append(state_val)
