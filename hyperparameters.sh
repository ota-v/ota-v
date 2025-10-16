# OTA (Ours)
python main.py --env_name=pointmaze-medium-navigate-v0 --agent=agents/ota.py --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.abstraction_factor=5
python main.py --env_name=pointmaze-large-navigate-v0 --agent=agents/ota.py --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.abstraction_factor=5
python main.py --env_name=pointmaze-giant-navigate-v0 --agent=agents/ota.py --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.abstraction_factor=5

python main.py --env_name=pointmaze-medium-stitch-v0 --agent=agents/ota.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.abstraction_factor=5
python main.py --env_name=pointmaze-large-stitch-v0 --agent=agents/ota.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.abstraction_factor=5
python main.py --env_name=pointmaze-giant-stitch-v0 --agent=agents/ota.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.abstraction_factor=5

python main.py --env_name=antmaze-medium-navigate-v0 --agent=agents/ota.py --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.abstraction_factor=5
python main.py --env_name=antmaze-large-navigate-v0 --agent=agents/ota.py --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.abstraction_factor=5
python main.py --env_name=antmaze-giant-navigate-v0 --agent=agents/ota.py --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.abstraction_factor=5

python main.py --env_name=antmaze-medium-stitch-v0 --agent=agents/ota.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.abstraction_factor=5
python main.py --env_name=antmaze-large-stitch-v0 --agent=agents/ota.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.abstraction_factor=5
python main.py --env_name=antmaze-giant-stitch-v0 --agent=agents/ota.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.abstraction_factor=5

python main.py --env_name=antmaze-medium-explore-v0 --agent=agents/ota.py --agent.actor_p_randomgoal=1.0 --agent.actor_p_trajgoal=0.0 --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.abstraction_factor=5
python main.py --env_name=antmaze-large-explore-v0 --agent=agents/ota.py --agent.actor_p_randomgoal=1.0 --agent.actor_p_trajgoal=0.0 --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.abstraction_factor=10

python main.py --env_name=humanoidmaze-medium-navigate-v0 --agent=agents/ota.py --agent.discount=0.995 --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.subgoal_steps=100 --agent.abstraction_factor=20
python main.py --env_name=humanoidmaze-large-navigate-v0 --agent=agents/ota.py --agent.discount=0.995 --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.subgoal_steps=100 --agent.abstraction_factor=20
python main.py --env_name=humanoidmaze-giant-navigate-v0 --agent=agents/ota.py --agent.discount=0.995 --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.subgoal_steps=100 --agent.abstraction_factor=20

python main.py --env_name=humanoidmaze-medium-stitch-v0 --agent=agents/ota.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.discount=0.995 --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.subgoal_steps=100 --agent.abstraction_factor=20
python main.py --env_name=humanoidmaze-large-stitch-v0 --agent=agents/ota.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.discount=0.995 --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.subgoal_steps=100 --agent.abstraction_factor=20
python main.py --env_name=humanoidmaze-giant-stitch-v0 --agent=agents/ota.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.discount=0.995 --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.subgoal_steps=100 --agent.abstraction_factor=20

# HIQL
python main.py --env_name=pointmaze-medium-navigate-v0 --agent=agents/hiql.py --agent.high_alpha=3.0 --agent.low_alpha=3.0
python main.py --env_name=pointmaze-large-navigate-v0 --agent=agents/hiql.py --agent.high_alpha=3.0 --agent.low_alpha=3.0
python main.py --env_name=pointmaze-giant-navigate-v0 --agent=agents/hiql.py --agent.discount=0.995 --agent.high_alpha=3.0 --agent.low_alpha=3.0

python main.py --env_name=pointmaze-medium-stitch-v0 --agent=agents/hiql.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.high_alpha=3.0 --agent.low_alpha=3.0
python main.py --env_name=pointmaze-large-stitch-v0 --agent=agents/hiql.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.high_alpha=3.0 --agent.low_alpha=3.0
python main.py --env_name=pointmaze-giant-stitch-v0 --agent=agents/hiql.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.discount=0.995 --agent.high_alpha=3.0 --agent.low_alpha=3.0

python main.py --env_name=antmaze-medium-navigate-v0 --agent=agents/hiql.py --agent.high_alpha=3.0 --agent.low_alpha=3.0
python main.py --env_name=antmaze-large-navigate-v0 --agent=agents/hiql.py --agent.high_alpha=3.0 --agent.low_alpha=3.0
python main.py --env_name=antmaze-giant-navigate-v0 --agent=agents/hiql.py --agent.discount=0.995 --agent.high_alpha=3.0 --agent.low_alpha=3.0

python main.py --env_name=antmaze-medium-stitch-v0 --agent=agents/hiql.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.high_alpha=3.0 --agent.low_alpha=3.0
python main.py --env_name=antmaze-large-stitch-v0 --agent=agents/hiql.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.high_alpha=3.0 --agent.low_alpha=3.0
python main.py --env_name=antmaze-giant-stitch-v0 --agent=agents/hiql.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.discount=0.995 --agent.high_alpha=3.0 --agent.low_alpha=3.0

python main.py --env_name=antmaze-medium-explore-v0 --agent=agents/hiql.py --agent.actor_p_randomgoal=1.0 --agent.actor_p_trajgoal=0.0 --agent.high_alpha=10.0 --agent.low_alpha=10.0
python main.py --env_name=antmaze-large-explore-v0 --agent=agents/hiql.py --agent.actor_p_randomgoal=1.0 --agent.actor_p_trajgoal=0.0 --agent.high_alpha=10.0 --agent.low_alpha=10.0

python main.py --env_name=humanoidmaze-medium-navigate-v0 --agent=agents/hiql.py --agent.discount=0.995 --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.subgoal_steps=100
python main.py --env_name=humanoidmaze-large-navigate-v0 --agent=agents/hiql.py --agent.discount=0.995 --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.subgoal_steps=100
python main.py --env_name=humanoidmaze-giant-navigate-v0 --agent=agents/hiql.py --agent.discount=0.995 --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.subgoal_steps=100

python main.py --env_name=humanoidmaze-medium-stitch-v0 --agent=agents/hiql.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.discount=0.995 --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.subgoal_steps=100
python main.py --env_name=humanoidmaze-large-stitch-v0 --agent=agents/hiql.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.discount=0.995 --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.subgoal_steps=100
python main.py --env_name=humanoidmaze-giant-stitch-v0 --agent=agents/hiql.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.discount=0.995 --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.subgoal_steps=100

# OTA (carefully tuned hyperparameters)
# python main.py --env_name=pointmaze-large-stitch-v0 --agent=agents/ota.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.high_alpha=1.0 --agent.low_alpha=3.0 --agent.subgoal_steps=20 --agent.abstraction_factor=10
# python main.py --env_name=pointmaze-giant-stitch-v0 --agent=agents/ota.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.high_alpha=5.0 --agent.low_alpha=3.0 --agent.subgoal_steps=20 --agent.abstraction_factor=5

# python main.py --env_name=antmaze-giant-navigate-v0 --agent=agents/ota.py --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.subgoal_steps=16 --agent.abstraction_factor=4

# python main.py --env_name=antmaze-large-stitch-v0 --agent=agents/ota.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.high_alpha=1.0 --agent.low_alpha=3.0 --agent.abstraction_factor=5
# python main.py --env_name=antmaze-giant-stitch-v0 --agent=agents/ota.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.subgoal_steps=30 --agent.abstraction_factor=10

# python main.py --env_name=humanoidmaze-large-stitch-v0 --agent=agents/ota.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.discount=0.995 --agent.high_alpha=1.0 --agent.low_alpha=3.0 --agent.subgoal_steps=100 --agent.abstraction_factor=20
# python main.py --env_name=humanoidmaze-giant-stitch-v0 --agent=agents/ota.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.discount=0.995 --agent.high_alpha=0.5 --agent.low_alpha=3.0 --agent.subgoal_steps=100 --agent.abstraction_factor=20
