# Generalised ML Models

> From-scratch implementations of core deep learning models which are configurable, data-agnostic, mathematically transparent.  
> Core: fully connected networks and CNNs built in NumPy, handling both classification and regression.  
> Status: actively ongoing development on self-structuring architecture module in development.

---

This is another project I was working on. I have many such projects on hold that I will slowly publish here.

The goal is to make the popular deep learning models:
- from scratch
- generalised so one can easily pick them up and use them to analyse any type of dataset
- with easily modifiable hyperparameters

The secondary goal is that none of the models are tied to a specific domain. The CNN for instance works on any structured data, not just images.

## So far

**Fully Connected Network**
- handles both classification and regression from the same implementation
- the model adjusts its output layer and loss function based on the task
- aimed at reducing friction between having a dataset and actually training on it

**Convolutional Neural Network**
- detects patterns in any structured data with a regular spatial or sequential structure
- kernel geometry is fully configurable
- not restricted to image inputs

## In active development

**Self-structuring architecture module**: The most interesting open problem in the project right now. The idea is a module that analyses statistical properties of the input dataset and selects the number of layers, kernel sizes, and activation functions before training begins. Started as a practical convenience feature and has turned into a genuine research question.

**Upcoming**

- LSTM
- NLP pipeline
- Word2Vec
- Reinforcement learning agent (experiments currently running on Kaggle)
