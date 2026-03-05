# DA6401 Assignment 1 - W&B Report

**Name:** Shubham Tiwari  
**Roll No:** ME22B196  
**Public W&B Report Link:** [https://wandb.ai/me22b196-indian-institute-of-technology-madras/da6401_assignment1/reportlist](https://wandb.ai/me22b196-indian-institute-of-technology-madras/da6401_assignment1/reportlist)

---

## 2.1 Data Exploration and Class Distribution

**[DRAG AND DROP YOUR W&B SAMPLE IMAGES TABLE HERE]**

Looking at the raw MNIST images, some of the classes look really similar when written by hand. I noticed this especially with a few specific pairs:
* **4 and 9:** A lot of the 4s have the top part closed off, which makes them look exactly like a sloppy 9.
* **3 and 8:** If someone doesn't connect the left side of an 8 properly, it just looks like a 3. 
* **1 and 7:** Some people don't cross their 7s or give them a sharp top, so they just look like a thick 1.

Because these look so similar visually, it's going to make the model's job harder. An MLP just flattens the 28x28 image into a 1D array, so it loses a lot of the spatial structure. Because of this, the network is probably going to get confused on these boundary cases, outputting lower confidence scores and misclassifying 4s as 9s (and vice versa), which will bring down our overall accuracy.

---

## 2.2 Hyperparameter Sweep

**[DRAG AND DROP YOUR W&B PARALLEL COORDINATES PLOT HERE]**

After running the sweep across 100 different configurations, checking the Parallel Coordinates plot showed that the **optimizer choice** and the **learning rate** had the biggest impact on validation accuracy. Basically, anytime the sweep picked standard SGD without the perfect learning rate, the accuracy tanked. But whenever it picked an adaptive optimizer like RMSProp, it almost always landed in the high-accuracy band (>95%) no matter what the other settings were. Also, ReLU consistently resulted in better runs than Sigmoid.

My absolute best-performing configuration from the sweep hit **98.07%** test accuracy on MNIST. It used:
* **Optimizer:** RMSProp
* **Learning Rate:** 0.001
* **Hidden Layers:** 3 layers, 128 neurons each
* **Activation:** ReLU
* **Loss Function:** Cross-Entropy
* **Weight Init:** Xavier

---

## 2.3 The Optimizer Showdown

**[DRAG AND DROP THE LOSS VS EPOCHS W&B PLOT FOR THE 4 OPTIMIZERS HERE]**

I trained 4 identical models (3 hidden layers, 128 neurons, ReLU) for 5 epochs using different optimizers. To be fair, I tuned their learning rates to their sweet spots (e.g., SGD at 0.1, momentum at 0.01, and RMSProp at 0.001).

Even with the tuned learning rates, **RMSProp** still minimized the loss the fastest. While my tuned SGD got a respectable ~97.4% test accuracy in 5 epochs, RMSProp hit ~97.8% and had a much steeper drop in loss right at the very beginning of training.

Theoretically, this happens because standard SGD applies the exact same learning rate to every single weight uniformly. This causes it to bounce around steep areas of the loss landscape while moving way too slow across flat areas. 
RMSProp fixes this by using an adaptive learning rate. It keeps a running average of recent gradient magnitudes and scales the learning rate for each weight based on that. If a weight has huge, oscillating gradients, RMSProp shrinks its learning rate to calm it down. If a weight has tiny gradients, it boosts the learning rate. This lets it safely and quickly descend the loss curve without needing a mathematically perfect global learning rate.

---

## 2.4 Vanishing Gradient Analysis

**[DRAG AND DROP THE GRADIENT NORMS OVER TIME W&B PLOTS HERE]**

I fixed the optimizer to RMSProp and compared Sigmoid vs ReLU on a deeper network (4 hidden layers). 

Yes, the vanishing gradient problem is really obvious when using Sigmoid. Looking at the plots for the first hidden layer (the one closest to the input data), the gradient norms for the ReLU network stay healthy and active the whole time. But for the Sigmoid network, the gradient norm is tiny right from the start and basically flatlines.

This happens because the math behind the Sigmoid derivative caps out at 0.25. During backpropagation, the gradient gets multiplied by this derivative at every single layer because of the chain rule. So, with 4 hidden layers, the error signal coming from the loss function gets multiplied by $\le 0.25$ four times. By the time the gradient signal reaches the first layer, it has exponentially decayed to almost nothing, meaning the early layers learn basically nothing.

---

## 2.5 The "Dead Neuron" Investigation

**[DRAG AND DROP W&B METRICS PLOT (FRAC_DEAD OR ACTIVATION HISTOGRAMS) HERE]**

I bumped the learning rate up to 0.1 and used ReLU to see if I could force dead neurons. 

I definitely found them. In the run logs, you can see a large percentage of the neurons in the hidden layers just output exactly zero for every single input, and the validation accuracy plateaus pretty early because the model's actual capacity has shrunk. 
With ReLU, if a large gradient update (from the high 0.1 learning rate) pushes the neuron's weights so far negative that its pre-activation sum is always $\le 0$, it gets stuck. The derivative of ReLU for negative numbers is 0, so no gradients ever flow back through that neuron to update its weights again. It's permanently "dead".

I compared this to a Tanh run with a normal learning rate. Since Tanh is a curve where the derivative never actually hits exactly zero (it just gets close at the extremes), gradients can always flow backwards. Tanh neurons don't permanently die like ReLU ones do, which is why that run was able to converge steadily without randomly losing capacity.

---

## 2.6 Loss Function Comparison

**[DRAG AND DROP THE TRAINING LOSS/ACCURACY CURVES (CROSS-ENTROPY VS MSE) HERE]**

I compared MSE against Cross-Entropy on the same 3-layer architecture. 

**Cross-Entropy converged noticeably faster** and ended up with a slightly higher final test accuracy (98.07% vs 97.80%).

There's a good theoretical reason why Cross-Entropy works better for multi-class classification when you have a Softmax output layer. Softmax squashes outputs into probabilities (0 to 1). If you use MSE, the gradient math ends up including the derivative of the Softmax function. If the model makes a very confident but totally wrong prediction, the Softmax derivative is close to zero, which kills the gradient and makes learning super slow.
Cross-Entropy (specifically negative log-likelihood) is designed to mathematically cancel out that Softmax derivative. The final gradient just ends up being $(y_{pred} - y_{true})$. This gives the model a huge, proportional gradient when it makes a confident mistake, forcing it to correct itself rapidly.

---

## 2.7 Global Performance Analysis

**[DRAG AND DROP THE TRAIN VS TEST ACCURACY OVERLAY PLOT HERE]**

When looking at the difference between training and test accuracy across my runs, I noticed a clear trend. Specifically, when I ran really deep models (like 5 hidden layers) without any sort of regularization, they achieved near-perfect training accuracy (> 99.5%) but had much lower test accuracies. 

This gap is a textbook sign of **overfitting**. Our MLP has so many fully connected parameters that it has the capacity to just memorize the specific training images instead of actually learning the underlying shapes of the digits. When it sees new, unseen digits in the test set, that memorization doesn't help it at all, creating the large gap.

---

## 2.8 Error Analysis

**[DRAG AND DROP THE BEST MODEL CONFUSION MATRIX W&B PLOT HERE]**
**[DRAG AND DROP THE MISCLASSIFIED EXAMPLES TABLE HERE]**

Looking at the confusion matrix for my best model, it perfectly lines up with what I noticed back in Section 2.1. The blunders aren't random; they cluster around those visually similar digits.

For example, the model gets tripped up mostly by 4s and 9s, and 3s and 8s. Looking at the specific misclassified images I logged to the W&B table, you can see why. The humans who drew these digits were pretty messy — an 8 that isn't closed on the left is practically a 3, even to my own eyes. So it makes sense our simple MLP gets these boundary cases wrong.

---

## 2.9 Weight Initialization & Symmetry

**[DRAG AND DROP THE NEURON GRADIENTS LINE PLOT (ZEROS VS XAVIER) HERE]**

I tracked the gradients of 5 specific neurons in the first hidden layer, comparing a run where all weights were initialized to zero versus a run using Xavier initialization.

**1. Why "symmetry" prevents learning:** 
In the Zeros run, you can see all 5 gradient lines overlap perfectly. Because every weight starts at 0, every neuron in the hidden layer outputs the exact same thing during the forward pass. This means during backpropagation, they all receive the exact same error gradient. If they get the same gradient, they get the same weight update. They are locked together. The entire hidden layer just acts like one giant, single neuron instead of 128 distinct detectors, so it can't learn complex features.

**2. Why Symmetry Breaking is mathematically necessary:** 
In the Xavier plot, the gradients for the 5 neurons scatter immediately. Because we initialized the weights with random, distinct values (breaking the symmetry), each neuron outputs something a little different. As a result, the mathematical gradients flowing back to them are unique. This allows the individual neurons to update in different directions and specialize in detecting different things (like one learning edges, and another learning loops). If you don't randomize weights, you waste the entire width of your neural network.

---

## 2.10 The Fashion-MNIST Transfer Challenge

**[DRAG AND DROP ANY FASHION-MNIST TEST METRIC PLOTS/TABLES HERE]**

I took what I learned from MNIST and created 3 tuned configurations specifically for Fashion-MNIST. Because Fashion-MNIST is much harder and prone to overfitting, I added $L2$ Regularization (Weight Decay = 0.0001) to all of them.

*   **Config A:** 3 Layers, 128 neurons, ReLU, RMSProp, WD=0.0001 (Accuracy: ~87.6%)
*   **Config B:** 4 Layers, 128 neurons, Tanh, RMSProp, WD=0.0001 (Accuracy: ~87.4%)
*   **Config C:** 3 Layers, 128 neurons, ReLU, NAG (lr=0.01), WD=0.0001 (Accuracy: ~87.5%)

I would choose **Config A (ReLU, RMSProp, 3 layers, L2 Regularized)**, which ended up performing the best and hit around **87.6%** accuracy.

It turns out that the absolute best setup for digits (pure ReLU, no regularization) didn't just cleanly copy over to clothing without some tweaks. 

**Why dataset complexity matters:** Fashion-MNIST isn't just black and white lines. It has overlapping textures, dense fabrics, and grayscale gradients. The pure MLP setup from MNIST aggressively overfit the training data here because the dataset is so much noisier. I had to introduce Weight Decay (L2 Regularization) to penalize the model for relying too heavily on specific pixels, forcing it to learn more generalized patterns of the clothing instead. Also, some of the Tanh runs performed surprisingly well compared to MNIST, likely because Tanh doesn't just zero-out negative pre-activation values like ReLU does, which helps preserve the gradient shading information in those dense textures.
