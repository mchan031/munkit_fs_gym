import argparse
import stable_baselines3
import gymnasium as gym
import os
from stable_baselines3.common.callbacks import StopTrainingOnRewardThreshold, StopTrainingOnNoModelImprovement, EvalCallback, CallbackList
# from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_util import make_vec_env
# from stable_baselines3.common.vec_env import VecVideoRecorder, DummyVecEnv
from racing_car_env import RacingCarEnv

model_dir = "racing_models"
log_dir = "racing_logs"




def make_env(render_mode = None):
    # return gym.make(args.gym_env, render_mode=render_mode)
    return RacingCarEnv(render_mode=render_mode)

def concat_videos(video_dir, output_path):
    pass

# def record_eval_

def get_next_run_dir(base_dir, run_name):
    i = 1
    while True:
        run_dir = os.path.join(base_dir, f"{run_name}_{i}")
        if not os.path.exists(run_dir):
            os.makedirs(run_dir)
            return run_dir
        i += 1

def train():

    run_dir = get_next_run_dir(model_dir, f'CustomCarRacing_{args.sb3_algo}')

    train_env = make_vec_env(
        make_env,
        n_envs=8,
    )

    eval_env = make_vec_env(
        make_env,
        n_envs=1,
    )

    model = sb3_class("MlpPolicy", train_env, verbose=1, tensorboard_log=log_dir)

    callback_on_best = StopTrainingOnRewardThreshold(reward_threshold=400, verbose=1)

    stop_train_callback = StopTrainingOnNoModelImprovement(max_no_improvement_evals=5, min_evals = 10000, verbose=1)

    eval_callback = EvalCallback(
        eval_env=eval_env,
        eval_freq=5000,
        callback_on_new_best=callback_on_best,
        callback_after_eval=stop_train_callback,
        verbose=1,
        best_model_save_path=run_dir
    )

    model.learn(total_timesteps=1000000, tb_log_name=f"CustomCarRacing_{args.sb3_algo}", callback=eval_callback)
    model.save(os.path.join(run_dir, 'last_model'))
    # model.save(os.path.join(model_dir, f'{args.gym_env}_{args.sb3_algo}/last_model'))

def test(gym_env, path_to_model):
    model = sb3_class.load(path_to_model, env=gym_env)
    obs, info = gym_env.reset()
    done = False
    extra_steps = 50

    while not done:
        action, _states = model.predict(obs)
        obs, reward, terminated, truncated, info = gym_env.step(action)

        if terminated or truncated:
            extra_steps -= 1
            if extra_steps < 0:
                done = True
                break
        


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SB3 Train or Test Model")
    # parser.add_argument('gym_env', help="Gynasium Environment")
    parser.add_argument('sb3_algo', help="Stable Baselines3 Algorithm", choices=[
        'A2C', 'DDPG', 'DQN', 'HER', 'PPO', 'SAC', 'TD3'
    ])
    parser.add_argument('-t', '--train', action='store_true', help="Train the model")
    parser.add_argument('-e', '--test', metavar='path_to_model')
    # parser.add_argument('-')
    args = parser.parse_args()

    sb3_class = getattr(stable_baselines3, args.sb3_algo)

    if args.train:
        # gym_env = gym.make(args.gym_env, render_mode=None)
        # gym_env = Monitor(gym_env) 
        train()

    if args.test:
        if os.path.isfile(args.test) is False:
            raise ValueError(f"Model file '{args.test}' does not exist.")

        # gym_env = gym.make(args.gym_env, render_mode="human")
        gym_env = make_env(render_mode="human")
        test(gym_env, args.test)