# Neural Fuzzy Ally

A small TSK (Takagi-Sugeno-Kang) **Neural Fuzzy System** designed for learning ally following behavior from human demonstration.

## Features
![alt text](readme_assets/overview.png)

- **Fuzzy Inference Engine**: Evaluates rule membership functions (Distance: *Near, Medium, Far*; Relative Speed: *Approach, Depart*) to determine ally acceleration.
- **Real-Time Gradient Descent Learning**: Demonstrate the following movement and let the AI learn.
- **Visual Debug Dashboard**: Live progress bars tracking membership values and current training loss.
- **Model Storage**: Save and load trained model coefficients to/from a local text file.

## Getting Started

### Prerequisites
Make sure you have `numpy` and `raylib` (`pyray`) installed in your Python environment:
```bash
pip install numpy raylib
```

### Running the Application
Launch the simulation from the project root directory:
```bash
python main.py
```

## Usage Guide & Controls

### Normal Mode
AI ally (blue) uses the current fuzzy coefficients to automatically follow the player (red).

- **`[A] / [D]`**: Move the Player left or right.

### Training Mode
Toggle learning to manually train the fuzzy rules:
- **`[M]`**: Toggle AI Learning Mode
- **`[Left Arrow] / [Right Arrow]`**: Manually move the Ally to keep up with the player.
- As you demons
trate the following behavior, the AI updates its rules using gradient descent.
    - **LMS Error** bar displays the tracking loss.

### Model Management
Save or restore your trained coefficients at any time:
- **`[S]`**: Save the current model coefficients to `coeffs.txt`.
- **`[L]`**: Load saved model coefficients from `coeffs.txt`.

## Result Demo: Pretrained Model
Normal following:
![alt text](readme_assets/normal_following.gif)

Fast following when player stop or approaching ally:
![alt text](readme_assets/fast_following.gif)

Copy-paste `/pretrained_models/coeff.txt` into root directory to load and try it!

## P.S.
This project is copiloted with [Antigravity IDE](https://antigravity.google/). 
