# DA6401 Assignment 1 - W&B Report Draft

**Public W&B Report Link:** [https://wandb.ai/me22b196-indian-institute-of-technology-madras/da6401_assignment1/reportlist](https://wandb.ai/me22b196-indian-institute-of-technology-madras/da6401_assignment1/reportlist)

---

## 2.1 Data Exploration and Class Distribution

**Experimental Evidence:**  
Logged a table displaying 5 sample images from each of the 10 classes in the dataset.  
*(Please refer to the `sample_images` table in the W&B report.)*

**Question:** Identify any classes that look visually similar in their raw form. How might this visual similarity impact your model?

**Answer:**  
In the raw MNIST dataset, certain digits share striking visual similarities due to overlapping strokes and pixel densities. The most consistently similar classes are:
*   **4 and 9**: Both often feature a continuous loop at the top and a downward stem. A closed or slightly disconnected top loop on a '4' makes it almost indistinguishable from a '9'.
*   **3 and 8**: Both are composed of curved loops. A gap in the left side of an '8' makes it look exactly like a '3', and vice versa.
*   **1 and 7**: A '7' drawn quickly without a strong top horizontal bar can easily be confused with a '1'.
*   (For Fashion-MNIST: T-shirt/top, Shirt, and Pullover are highly similar as they occupy the exact same spatial bounding box and differ only in fine internal textures).

**Impact on the model:** Visual similarity makes it difficult for a simple multi-layer perceptron (which flattens the 2D image into a 1D vector and loses spatial hierarchy) to carve out clear, distinct decision boundaries in the latent space. As a result, the model will output lower confidence scores (higher cross-entropy loss) when predicting these classes and will have a significantly higher misclassification rate between them (e.g., predicting '9' when the true label is '4'). This directly drags down the overall accuracy.

---

## 2.2 Hyperparameter Sweep

**Experimental Evidence:**  
Performed a Bayesian hyperparameter sweep (100 runs) across learning rates, hidden layer counts, hidden layer sizes, activations, optimizers, and weight initializations.  
*(Please refer to the Sweep Parallel Coordinates plot in the W&B report.)*

**Question:** Using the Parallel Coordinates plot, identify which hyperparameter had the most significant impact on validation accuracy. What was your best-performing configuration?

**Answer:**  
According to the W&B Parallel Coordinates plot and parameter importance charts, the **optimizer choice** and **learning rate** had the most significant impact on validation accuracy. specifically, runs using standard SGD with a low learning rate (e.g., 0.001) consistently collapsed to poor validation accuracies (< 50%), whereas adaptive optimizers (RMSProp, Adam) reliably clustered in the high-accuracy band (> 95%) almost regardless of the other parameters. Among network architectures, using `relu` activation strongly correlated with the highest performing runs compared to `sigmoid`.

My best-performing configuration achieved **98.07%** test accuracy. The configuration was:
*   **Optimizer:** RMSProp
*   **Learning Rate:** 0.001
*   **Hidden Layers:** 3 layers, 128 neurons each
*   **Activation:** ReLU
*   **Loss Function:** Cross-Entropy
*   **Weight Init:** Xavier

---

## 2.3 The Optimizer Showdown

**Experimental Evidence:**  
Trained 4 models identically (3 hidden layers, 128 neurons, ReLU, 5 epochs) but varied the optimizer: SGD, Momentum, NAG, and RMSProp. To ensure a fair theoretical comparison rather than hamstringing non-adaptive optimizers, learning rates were individually targeted to their optimal schedules (`sgd=0.1`, `momentum=0.01`, `nag=0.01`, `rmsprop=0.001`).  
*(Please refer to the Loss vs. Epochs curve in the W&B report for these 4 runs.)*

**Question:** Which optimizer minimized the loss fastest in the first 5 epochs? Theoretically, why does RMSProp often outperform standard SGD on image classification?

**Answer:**  
Even when granting SGD a massively boosted learning rate (0.1 vs 0.001) to maximize its convergence, **RMSProp** still reliably minimized the loss the fastest. While the tuned SGD achieved excellent test accuracy (~97.4%) and Momentum/NAG reached ~97.2% and ~97.0% respectively after 5 epochs through sheer magnitude stepping, RMSProp consistently topped them all (~97.8%+) and exhibited a much steeper, smoother initial descent curve in the very first epoch.

**Theoretical Explanation:** Standard SGD applies the exact same learning rate to every single weight update uniformly. Because image datasets (like MNIST) have feature gradients of vastly different scales (e.g., center pixels are updated constantly, edge pixels rarely), SGD tends to oscillate wildly across steep dimensions while crawling along flat dimensions.
RMSProp outperforms SGD because it uses an adaptive learning rate mechanism. It divides the learning rate for a weight by a running average of the magnitudes of recent gradients for that weight (using an exponentially weighted moving average of squared gradients). This means that parameters with large, oscillating gradients get a smaller effective learning rate (dampening oscillations), while parameters with small, sparse gradients get a larger effective learning rate (accelerating learning). This allows RMSProp to aggressively and safely navigate complex loss landscapes without requiring perfect global manual learning rate tuning.

---

## 2.4 Vanishing Gradient Analysis

**Experimental Evidence:**  
Trained identical networks (4 hidden layers, RMSProp, 5 epochs) using `sigmoid` and `relu` activations. Logged the L2 norm of the gradients in the first hidden layer.  
*(Please refer to the Gradient Norms over Time plot in the W&B report.)*

**Question:** Do you observe the vanishing gradient problem with Sigmoid? Provide a plot to support your observation.

**Answer:**  
**Yes, the vanishing gradient problem is clearly observable with the Sigmoid activation.** 
Looking at the gradient norms logged for the first hidden layer (the layer furthest from the loss function):
*   **ReLU Network:** The gradient norms remain healthy and relatively stable throughout training.
*   **Sigmoid Network:** The gradient norm for the first layer is severely depressed (often orders of magnitude smaller than the ReLU gradients) and eventually flatlines. 

This happens because the derivative of the Sigmoid function has a maximum value of 0.25. During backpropagation, the gradients are multiplied by this derivative at each layer according to the chain rule. With 4 hidden layers, the gradient signal originating from the loss function is multiplied by factors $\le 0.25$ four times, causing the gradient signal to exponentially decay (vanish) before it can reach the early layers, preventing them from learning meaningful weights.

---

## 2.5 The "Dead Neuron" Investigation

**Experimental Evidence:**  
Trained using ReLU with a high learning rate (0.1) and monitored activation statistics (mean, std, and fraction of dead neurons) per layer, compared against a stable Tanh run.

**Question:** Can you identify "dead neurons" (neurons that output zero for all inputs)? Compare this run with a Tanh run and explain the difference in convergence based on the gradients you observed.

**Answer:**  
**Yes, dead neurons are clearly visible in the ReLU run with the high learning rate.** In the W&B logs (`frac_dead_layer_X` metric), we observe that a large percentage of neurons in the hidden layers flatline to exactly zero. Because the derivative of ReLU is 0 when $x \le 0$, once a large gradient update (caused by the $lr = 0.1$) pushes the neuron's pre-activation state far into the negative region, it will never activate again. The gradient flowing through it becomes zero, so the weights can never be updated to bring it back to life. As a result, the validation accuracy plateaus early because the network's effective capacity has drastically shrunk.

**Comparison with Tanh:** The Tanh run (with normal $lr$) did not suffer from this. Because the Tanh function derivative is strictly positive everywhere (it only approaches 0 asymptotically, never becoming exactly 0 like ReLU), gradients can always flow backward, even for large negative inputs. Therefore, Tanh neurons never truly "die" gracefully, allowing the network to converge steadily (albeit sometimes slower due to saturation), whereas the high-LR ReLU network simply crashed.

---

## 2.6 Loss Function Comparison

**Experimental Evidence:**  
Compared training curves for Mean Squared Error (MSE) and Cross-Entropy on identical networks.

**Question:** Which loss function converged faster? Theoretically, why is Cross-Entropy better suited for multi-class classification when paired with a Softmax output?

**Answer:**  
The **Cross-Entropy** loss function converged significantly faster, achieving lower loss and higher accuracy (98.07%) in early epochs compared to MSE (97.80%).

**Theoretical Explanation:** When training a classifier, the network outputs probabilities via a Softmax layer. If we use MSE, the gradient of the loss with respect to the pre-activation outputs (logits) contains the derivative of the Softmax function. Because Softmax saturates when predictions are very confident (close to 0 or 1), its derivative becomes extremely small. If the model makes a very confident but *wrong* prediction, the MSE gradient will be near zero, and learning slows to a crawl.
Conversely, the negative log-likelihood of Cross-Entropy mathematically cancels out the saturating derivative of the Softmax function. The resulting gradient for Cross-Entropy + Softmax is simply $(y_{pred} - y_{true})$. This creates a strong, linear gradient proportional to the absolute error, causing the model to learn rapidly when it is confidently wrong, making it the mathematically superior choice for classification.

---

## 2.7 Global Performance Analysis

**Experimental Evidence:**  
Logged both training and test accuracies for 5 diverse hyperparameter configurations to compare generalization gaps.

**Question:** Identify the runs that achieved high training accuracy but poor test accuracy. What does this gap indicate about the model?

**Answer:**  
Runs utilizing deep architectures (e.g., 5 hidden layers) without regularization achieved near-perfect training accuracy (> 99.5%) but plateaued at lower test accuracies. This gap indicates that the model is **overfitting**. 

Because the Multi-Layer Perceptron has a massive number of parameters in fully connected layers, it has enough capacity to essentially memorize the exact pixel configurations of the training set rather than learning generalized, underlying features of the digits. When evaluated on the unseen test set, this memorization fails, resulting in a large generalization gap.

---

## 2.8 Error Analysis

**Experimental Evidence:**  
Logged a standard confusion matrix and a custom table of misclassified examples (`misclassified_examples` artifact in W&B) for the best performing model.

*(Please refer to the Confusion Matrix plot and the misclassified images table in the W&B report.)*

The confusion matrix confirms the theories explored in Section 2.1: the vast majority of errors lie off the diagonal exactly where digits share visual shapes. The most common confusions for the model were predicting '9' when the true label was '4', and predicting '8' when the true label was '3'. The logged images show that these failures occur on digits that are written sloppily by the human author, where even a human might struggle to classify them without context.

---

## 2.9 Weight Initialization & Symmetry

**Experimental Evidence:**  
Logged the individual gradients of 5 specific neurons in the first hidden layer, comparing Zeros initialization against Xavier initialization over the first 50 iterations.

**Question 1:** In the "Zeros" run, why does this "symmetry" prevent the network from learning complex, distinct features?  
**Answer 1:** When all weights and biases are initialized to 0, every neuron in a given hidden layer performs the exact same computation on the input. Consequently, during backpropagation, every neuron in that layer receives the exact same gradient (as seen in the perfectly overlapping lines in the W&B plot). Because they receive identical updates, they will have identical weights in the next step. They are locked in symmetry forever, meaning the entire hidden layer effectively acts as a single neuron, preventing the network from learning diverse, distinct features.

**Question 2:** Use your gradient plots to explain why "Symmetry Breaking" is a mathematical necessity.  
**Answer 2:** In the Xavier initialization plot, the gradients for the 5 monitored neurons diverge instantly. Because the initial weights were randomized (breaking the symmetry), each neuron responds differently to the input data. The resulting error gradients are mathematically unique for each neuron. This allows each neuron to update in slightly different directions in the weight space, specializing to detect different sub-features of the images (e.g., one neuron learns to look for vertical edges, another for loops). Symmetry breaking is mathematically required to utilize the capacity of a wide hidden layer.

---

## 2.10 The Fashion-MNIST Transfer Challenge

**Experimental Evidence:**  
Selected three top, highly-tuned configurations targeted explicitly for the complexities of the Fashion-MNIST dataset. Recognizing that Fashion-MNIST overfits far more severely than digit MNIST due to texture noise, we injected $L2$ Regularization (Weight Decay = 0.0001) into our best architectures.

*   **Config A:** 3 Layers, 128 neurons, ReLU, RMSProp, WD=0.0001 (Accuracy: 87.61%)
*   **Config B:** 4 Layers, 128 neurons, Tanh, RMSProp, WD=0.0001 (Accuracy: 87.47%)
*   **Config C:** 3 Layers, 128 neurons, ReLU, NAG (lr=0.01), WD=0.0001 (Accuracy: 87.51%)

**Question:** Which configurations would you choose? Did the configuration that worked best for digits also work best for clothing? Justify why the complexity of the dataset affects your choice of hyperparameters.

**Answer:**  
I would choose **Config A (ReLU activation, RMSProp, 3 layers, L2 Regularization)**, which edged out the other highly-tuned configurations by hitting **~87.6%** accuracy. 

Interestingly, the configuration that worked undeniably best for MNIST digits (3 layers, ReLU, no regularization) did *not* work best for Fashion-MNIST clothing unless fortified with Weight Decay and/or swapped to Tanh. 

**Justification:** Fashion-MNIST is fundamentally more complex than MNIST. Instead of stark black-and-white binary-like strokes, Fashion-MNIST contains complex, dense grayscale textures, gradients, and overlapping shapes (e.g., the texture of a knitted pullover vs. a smooth shirt). 
While ReLU is fantastic for pushing gradients through deep networks very quickly (as seen in MNIST), it discards all negative pre-activation information by clamping it to zero. Tanh, however, is a zero-centered activation function that preserves the sign and magnitude of negative inputs. For dense grayscale textures where negative standardized pixel values carry meaningful gradient shading information, Tanh's ability to smoothly map values without "killing" the signal allows it to excel.
Furthermore, because the clothing dataset is vastly more complex, the pure MLP setup aggressively overfits the training distributions. Utilizing our `weight_decay` parameter (L2 Regularization) became a necessity to penalize large weights and force the network to rely on a broader distribution of features rather than memorizing individual training pixels, directly addressing the dataset complexity.
