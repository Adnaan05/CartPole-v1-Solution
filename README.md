# Description
This project consists of an implementation of a Reinforced Learning Architecture to solve the CartPole Gymnasium Problem. 
The goal is to make the cart balance the pole without it tilting more than 12 degrees. The environment is concluded "Solved" when the cart successfully balances the pole for about 500 frames. This implementation solved the problem by hitting the max score to 500.
You can check the CartPole problem description [Here.](https://gymnasium.farama.org/environments/classic_control/cart_pole/)




## Architecture
* `agent.py`: consists of the core Q-learning function, epsilon-greedy logic and state-digitization matrix.
* `simulation.py`: incorporated with training loop and a visual illustration of the trained agent in action.
* `main.py`: The primary script that will first search for trained weights, if not then will begin the training loop, along with the update of brain of the agent (The Q-table) and finally displays the visual illustration of the agent.

## Problems Faced
**1.** The initial problem was the continuous values of angular tilt of the pole where, even 0.001 difference of values were treated 
differently by the agent which was tampering the learning process. A simple solution to this was to desing and utilize a descritization function were we split the continous range of these angular values between -12 to 12 degrees to 
6 buckets that act as the border. 

**2.** The next problem was that the agent already found exploitations in first few frames despite the epsilon factor kept high at initial stages. The cause of this was because of the initialization of the Q-table with zeros, which meant tiny positive rewards influenced the agent to exploit in early stages itself. To address this, I initialized the Q-table with 10s. 


## Result
The project sucessfully solved the problem, balancing the pole for 500 frames which was the maximum threshold. Have a look at it:

![Result](Result.gif)

## How To Run
Execution of this project is simple.

**1.** Clone the repository.

**2.** Download the required libraries using `requirements.txt`.

**3.** You can then run the project with the command: `python main.py`. You can either run the train loop on your own with your custom parameters or use my Q Table.
