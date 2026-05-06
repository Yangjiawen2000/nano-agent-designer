import numpy as np

class MultiObjectiveReward:
    """
    Dynamic reward calculator for LNP design.
    Formula: R = alpha * bbb_prob + beta * norm(affinity_score) - gamma * tox_prob
    """
    def __init__(self, weights: dict = None, affinity_range: tuple = (0, 10)):
        """
        Args:
            weights: Dictionary containing 'alpha', 'beta', 'gamma'.
            affinity_range: (min, max) used for normalizing the affinity_score.
        """
        # Default weights
        self.weights = {
            'alpha': 1.0, # BBB Penetration
            'beta': 1.0,  # Affinity
            'gamma': 1.0  # Toxicity
        }
        if weights:
            self.weights.update(weights)
            
        self.affinity_range = affinity_range

    def update_weights(self, new_weights: dict):
        """Dynamically update calculation weights."""
        self.weights.update(new_weights)

    def _normalize_affinity(self, score):
        """Simple min-max normalization for affinity score."""
        amin, amax = self.affinity_range
        normalized = (score - amin) / (amax - amin + 1e-8)
        return np.clip(normalized, 0, 1)

    def calculate(self, bbb_prob: float, affinity_score: float, tox_prob: float) -> float:
        """
        Calculate the weighted reward.
        """
        norm_affinity = self._normalize_affinity(affinity_score)
        
        r = (self.weights['alpha'] * bbb_prob + 
             self.weights['beta'] * norm_affinity - 
             self.weights['gamma'] * tox_prob)
             
        return float(r)

    def __call__(self, *args, **kwargs):
        return self.calculate(*args, **kwargs)
