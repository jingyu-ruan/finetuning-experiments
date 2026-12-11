# Qualitative generation comparison

Models compared after the quantitative ranking: pretrained baseline plus the two lowest held-out perplexity fine-tunes from the measured runs (LoRA r=16 and LoRA r=64). Generation used greedy decoding with identical prompts and `max_new_tokens`.

## Condition summary

| Condition | Held-out perplexity | Trainable parameters | Train time (s) |
| --- | ---: | ---: | ---: |
| Pretrained baseline | 6.161 | 0 | 0.0 |
| LoRA r=16 | 3.792 | 12,615,680 | 17.1 |
| LoRA r=64 | 3.814 | 50,462,720 | 17.7 |

## Prompt responses

### overfitting (concept)

**Prompt:** Explain overfitting in simple terms.

**Pretrained baseline**

Overfitting is a phenomenon where the model trained on a small subset of the data (called the training set) becomes too similar to the data in the training set, leading to a loss of generalization ability. This means that the model is not able to generalize well to new data that is not part of the training set.  
  
In simple terms, overfitting occurs when the model learns to predict the same output for the same input for a large number of training examples. This means that the model is not able to generalize well to new data that is not part of

**LoRA r=16**

Overfitting is when the model is trained on a small portion of the data and then used to make predictions on new data. This can lead to poor generalization, as the model may not be able to accurately predict the outcome of new data. Overfitting can be prevented by using more data and by regularizing the model to prevent it from overfitting.

**LoRA r=64**

Overfitting is a problem in machine learning, where the model is trained on a small dataset and then used to make predictions on new data. This can lead to overfitting, where the model learns too much from the training data and does not generalize well to new data. Overfitting can lead to poor performance on new data, as the model may not be able to generalize well to new data.

### ml-bullets (instruction_following)

**Prompt:** Describe machine learning in exactly three bullet points.

**Pretrained baseline**

Machine learning is a field that involves the use of algorithms and data to learn from and make predictions based on data. Here are three bullet points that describe machine learning in a concise and easy-to-understand way:  
  
1. Machine learning is the process of using algorithms to learn from data and make predictions.  
2. Machine learning algorithms are designed to identify patterns and relationships in data, allowing for more accurate predictions.  
3. Machine learning can be used in a variety of industries, from finance to healthcare to marketing.

**LoRA r=16**

Machine learning is a field that involves the use of algorithms to learn from data and make predictions. It is a powerful tool for analyzing large amounts of data and identifying patterns and trends. Machine learning can be used in a variety of applications, including predictive maintenance, fraud detection, and personalized marketing.

**LoRA r=64**

Machine learning is a powerful tool that can be used to improve the performance of any system. It is a process that involves the use of algorithms to learn from data and make predictions. Machine learning can be used in a variety of applications, including:  
  
1. Predictive Analytics: Machine learning can be used to predict future events or outcomes based on historical data.  
  
2. Natural Language Processing: Machine learning can be used to analyze and understand natural language data, such as text or speech.  
  
3. Data Mining: Machine learning can be used to analyze large

### cats-mammals (reasoning)

**Prompt:** If all cats are mammals, are all mammals cats? Answer briefly and explain why.

**Pretrained baseline**

If all cats are mammals, then all mammals are cats. Cats are mammals, and all mammals are cats. This is because cats are a type of mammal, and all mammals are animals that have fur, a digestive system, and a respiratory system. Therefore, all mammals are cats.

**LoRA r=16**

All mammals are cats.

**LoRA r=64**

All mammals are cats, as all mammals are mammals.

### seasons (general_knowledge)

**Prompt:** Why do we have different seasons?

**Pretrained baseline**

The seasons are caused by the Earth's orbit around the Sun. The Earth's rotation around the Sun causes the Sun to move across the sky, causing the Sun to rise and set at different times throughout the year. The Earth's orbit around the Sun is a circle, and the Sun's position in the sky moves around the Earth's equator. This causes the seasons, which are the changes in the length of daylight and nighttime.  
  
The seasons are caused by the Earth's rotation around the Sun, which causes the Sun to move across the sky.

**LoRA r=16**

The seasons are caused by the Earth's rotation around the sun. The seasons are caused by the Earth's rotation around the sun, which causes the Earth to spin on its axis. The Earth's rotation causes the sun to move across the sky, causing the seasons to occur.

**LoRA r=64**

The seasons are caused by the Earth's rotation around the sun. The seasons are caused by the Earth's rotation around the sun, which causes the Earth to spin on its axis and the sun to move around the Earth. The seasons are caused by the Earth's rotation around the sun, which causes the Earth to spin on its axis and the sun to move around the Earth.

### summarize (summarization)

**Prompt:** Summarize the following paragraph in two sentences.

Parameter-efficient fine-tuning methods such as LoRA keep most pretrained weights frozen and learn a small set of adapter parameters. This can reduce memory and compute during training, but the resulting model may still differ from full fine-tuning in how closely it matches held-out reference text.

**Pretrained baseline**

LoRA (Limited-Resource Adapter) is a parameter-efficient fine-tuning method that preserves most pretrained weights while learning a small set of adapter parameters. This approach can reduce memory and compute during training, but the resulting model may still differ from full fine-tuning in how closely it matches held-out reference text.

**LoRA r=16**

The parameter-efficient fine-tuning method LoRA is able to keep most pretrained weights frozen and learn a small set of adapter parameters, which can reduce memory and compute during training. However, the resulting model may still differ from full fine-tuning in how closely it matches held-out reference text.

**LoRA r=64**

LoRA is a parameter-efficient fine-tuning method that can reduce memory and compute during training while still learning a small set of adapter parameters. However, the resulting model may still differ from full fine-tuning in how closely it matches held-out reference text.

### api (instruction_style)

**Prompt:** Explain what an API is like I'm five years old.

**Pretrained baseline**

An API (Application Programming Interface) is a set of functions, methods, or endpoints that allow two or more applications to communicate with each other. It is a set of rules and guidelines that define how data is exchanged between two applications.  
  
In simple terms, an API is like a bridge between two applications. It allows one application to communicate with another application, without having to write code or understand the inner workings of the other application. This makes it easier to develop and maintain applications, as it reduces the need for manual coding and ensures that the two applications are

**LoRA r=16**

An API is a set of rules that define how data is exchanged between two applications or systems. It is a set of rules that define how data is exchanged between two applications or systems. An API is a set of rules that define how data is exchanged between two applications or systems. It is a set of rules that define how data is exchanged between two applications or systems. An API is a set of rules that define how data is exchanged between two applications or systems. It is a set of rules that define how data is exchanged between two applications or systems. An API is

**LoRA r=64**

An API is a set of rules and guidelines that define how a software application or system should interact with other software applications or systems. An API is a set of rules and guidelines that define how a software application or system should interact with other software applications or systems.

