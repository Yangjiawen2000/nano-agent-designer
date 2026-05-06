from app.rl.reward import MultiObjectiveReward

def test_reward_logic():
    # 1. Initialize with default weights (1, 1, 1) and range (0, 10)
    reward_calc = MultiObjectiveReward(affinity_range=(0, 10))
    
    # Test normalization: affinity 5.0 -> 0.5
    # R = 1.0 * 0.8 + 1.0 * 0.5 - 1.0 * 0.1 = 1.2
    r = reward_calc.calculate(bbb_prob=0.8, affinity_score=5.0, tox_prob=0.1)
    print(f"Default Reward: {r}")
    assert abs(r - 1.2) < 1e-6
    
    # 2. Test Dynamic weight update
    # Set gamma to 5.0 (heavy penalty for toxicity)
    reward_calc.update_weights({'gamma': 5.0})
    # R = 1.0 * 0.8 + 1.0 * 0.5 - 5.0 * 0.1 = 0.8 + 0.5 - 0.5 = 0.8
    r_new = reward_calc.calculate(bbb_prob=0.8, affinity_score=5.0, tox_prob=0.1)
    print(f"Updated Reward (High Tox Penalty): {r_new}")
    assert abs(r_new - 0.8) < 1e-6
    
    # 3. Test Affinity Clipping
    # Affinity 15.0 with range (0, 10) should clip to 1.0
    # R = 1.0 * 1.0 + 1.0 * 1.0 - 5.0 * 0.0 = 2.0
    r_clip = reward_calc.calculate(bbb_prob=1.0, affinity_score=15.0, tox_prob=0.0)
    print(f"Clipped Reward: {r_clip}")
    assert abs(r_clip - 2.0) < 1e-6

    print("Reward class tests passed!")

if __name__ == "__main__":
    test_reward_logic()
