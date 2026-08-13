# **Asymmetric-Temporal-LLM — EASy-Inspired Symbolic Sequence Generation**

A domain-specific autoregressive Transformer designed for symbolic sequence generation from MIDI data.

This project explores an event-based representation of musical sequences using `NOTE` and `WAIT` tokens, combined with a Transformer architecture implemented in PyTorch and a stochastic autoregressive generation pipeline.

The main objective is to study how temporal event representation, causal attention, and controlled stochastic generation affect symbolic sequence generation.

---

## **1. Project Overview**

The project implements an end-to-end pipeline for symbolic sequence generation from MIDI data.

```text
MIDI Dataset
     │
     ▼
┌─────────────────────┐
│   preprocess.py     │
│   MIDI → Events     │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│      train.py       │
│ Vocabulary +        │
│ Next-Token Training │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│      model.py       │
│  MusicTransformer   │
└─────────┬───────────┘
          │
       Logits
          │
          ▼
┌─────────────────────┐
│agent_orchestrator.py│
│ Stochastic Sampling │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│   tokens2midi.py    │
│   Events → MIDI     │
└─────────────────────┘
```

The architecture separates:

- MIDI preprocessing
- symbolic event representation
- vocabulary construction
- Transformer-based sequence modeling
- autoregressive generation
- generation constraints
- MIDI reconstruction

This modular structure makes it possible to experiment independently with the data representation, model architecture, training process, and generation strategy.

---

## **2. Technical Architecture**

### **2.1 `preprocess.py` — MIDI Processing & Tokenization**

The preprocessing pipeline uses `miditoolkit` to convert MIDI files into symbolic event sequences.

For each MIDI file, the preprocessing stage:

- loads the MIDI file;
- selects the first instrument track;
- extracts the notes;
- sorts notes according to their start time;
- computes the temporal gap between consecutive notes;
- represents the sequence using `NOTE` and `WAIT` events;
- serializes the resulting sequences using Python `pickle`.

A simplified representation is:

```text
NOTE → WAIT → NOTE → NOTE → WAIT → NOTE
```

Each event contains a type and a value:

```text
("NOTE", 60)
("WAIT", 120)
("NOTE", 64)
("NOTE", 67)
("WAIT", 80)
("NOTE", 72)
```

`NOTE` events represent MIDI pitch values, while `WAIT` events represent temporal gaps between consecutive note events.

The current preprocessing configuration processes up to 500 MIDI files.

---

## **3. Asynchronous Temporal Representation**

The main representation explored in this project is an event-based temporal representation.

Instead of explicitly representing every position on a fixed temporal grid, the sequence records temporal gaps between consecutive note events.

For example:

```text
NOTE → WAIT → NOTE → NOTE → WAIT → NOTE
```

can be represented as:

```text
("NOTE", 60)
("WAIT", 120)
("NOTE", 64)
("NOTE", 67)
("WAIT", 80)
("NOTE", 72)
```

This representation avoids explicitly storing empty temporal positions between musical events.

The approach allows the autoregressive model to learn relationships between symbolic events and their temporal structure.

---

## **4. Transformer Architecture**

The sequence model is implemented in PyTorch using `nn.TransformerEncoder` and `nn.TransformerEncoderLayer`.

The architecture consists of:

```text
Input Token IDs
      │
      ▼
Token Embedding
      │
      ▼
Sinusoidal Positional Encoding
      │
      ▼
Causal Transformer
      │
      ▼
Linear Projection
      │
      ▼
Vocabulary Logits
```

The current model configuration is:

| Parameter | Value |
|---|---:|
| Embedding dimension | 128 |
| Attention heads | 8 |
| Transformer layers | 4 |
| Feed-forward dimension | 512 |
| Dropout | 0.1 |
| Maximum sequence length | 256 |

### **Sinusoidal Positional Encoding**

The model uses sinusoidal positional encoding to provide positional information to the Transformer:

$$
PE_{(pos,2i)}
=
\sin\left(
\frac{pos}{10000^{2i/d_{\text{model}}}}
\right)
$$

$$
PE_{(pos,2i+1)}
=
\cos\left(
\frac{pos}{10000^{2i/d_{\text{model}}}}
\right)
$$

### **Causal Attention Mask**

A causal attention mask is explicitly constructed to prevent the model from accessing future positions.

For a sequence of length $T$, the mask is defined as:

$$
M_{ij}
=
\begin{cases}
0 & \text{if } j \leq i \\
-\infty & \text{if } j > i
\end{cases}
$$

This ensures that the model operates in an autoregressive setting.

The underlying attention mechanism follows the standard Transformer formulation:

$$
\mathrm{Attention}(Q,K,V)
=
\mathrm{softmax}
\left(
\frac{QK^T}{\sqrt{d_k}} + M
\right)V
$$

The attention computation itself is provided by PyTorch's Transformer implementation, while the causal mask and surrounding model architecture are explicitly configured in the project.

---

## **5. Next-Token Prediction**

The training objective is autoregressive next-token prediction.

For each training example, a sequence of 100 tokens is used as input and the following token is used as the target.

For example:

```text
Input:
NOTE_60 WAIT_120 NOTE_64 WAIT_80 ...

Target:
NOTE_67
```

The model learns to predict the next symbolic event from the preceding context.

The training objective uses cross-entropy loss:

$$
\mathcal{L}
=
\mathrm{CrossEntropy}(\hat{y},y)
$$

The training configuration includes:

| Parameter | Value |
|---|---:|
| Sequence length | 100 |
| Batch size | 64 |
| Epochs | 50 |
| Learning rate | 0.0005 |
| Optimizer | Adam |
| Loss function | Cross-Entropy |

During training, the vocabulary is constructed from the symbolic events extracted from the MIDI dataset.

The vocabulary is serialized into `vocab.pkl` for later use during generation.

---

## **6. Autoregressive Generation**

The `agent_orchestrator.py` module implements the inference and generation pipeline.

After loading the trained model and vocabulary, the system generates symbolic sequences autoregressively.

At each generation step:

```text
Current Context
      │
      ▼
Transformer
      │
      ▼
Next-Token Logits
      │
      ▼
Temperature Scaling
      │
      ▼
Softmax
      │
      ▼
Multinomial Sampling
      │
      ▼
Next Token
      │
      └──────────────► Updated Context
```

The generation process uses the most recent 256 tokens as context:

```python
cond_seq = input_seq[:, -256:]
```

This allows the model to generate sequences longer than its context window while maintaining a bounded input length.

### **Temperature Sampling**

The logits are scaled using the temperature parameter:

$$
z'_i = \frac{z_i}{T}
$$

followed by a softmax operation:

$$
p_i =
\frac{\exp(z'_i)}
{\sum_j \exp(z'_j)}
$$

The next token is sampled from this probability distribution using multinomial sampling.

The current generation configuration uses:

```text
Temperature        = 0.95
Context length     = 256 tokens
Generation horizon = 1000 tokens
```

---

## **7. Generation Constraints**

The generation pipeline includes a simple structural constraint designed to prevent excessive temporal inactivity.

The system identifies `WAIT` and `TIME` tokens in the vocabulary.

If the four most recently generated tokens are all temporal waiting tokens, the probabilities of the corresponding `WAIT` and `TIME` tokens are suppressed for the next generation step.

Conceptually:

```text
NOTE → WAIT → WAIT → WAIT → WAIT
                              │
                              ▼
                    WAIT/TIME tokens blocked
                              │
                              ▼
                       New token sampled
```

This constraint helps prevent the generation process from remaining indefinitely in a waiting state.

The project also changes the random seed between generated compositions in order to produce different stochastic outputs.

---

## **8. EASy-Inspired Orchestration**

The project experiments with a lightweight orchestration layer inspired by the idea of separating generation control from the underlying sequence model.

The orchestrator is responsible for:

- loading the trained model;
- loading and reconstructing the vocabulary;
- preparing the initial generation prompt;
- controlling the generation horizon;
- controlling the sampling temperature;
- applying structural generation constraints;
- managing stochastic seeds;
- generating multiple independent compositions;
- reconstructing generated sequences as MIDI files.

Conceptually:

```text
                Generation Control
                       │
                       ▼
              ┌─────────────────┐
              │   Orchestrator  │
              │                 │
              │ Context Window  │
              │ Temperature     │
              │ Sampling        │
              │ WAIT Constraint │
              │ Random Seeds    │
              └────────┬────────┘
                       │
                       ▼
                Transformer
                       │
                       ▼
                    Logits
                       │
                       ▼
                 Next Token
```

The orchestrator generates five independent compositions using different random seeds.

This implementation should be considered an EASy-inspired experimental orchestration layer rather than a reproduction of the complete original EASy framework.

---

## **9. MIDI Reconstruction**

The `tokens2midi.py` module converts symbolic `NOTE` and `WAIT` events back into MIDI format.

`WAIT` events advance the current MIDI time, while `NOTE` events create MIDI notes at the corresponding position.

The current reconstruction configuration uses:

- Piano instrument (`program=0`)
- Velocity: 90
- Fixed note duration: 480 MIDI ticks

The reconstruction pipeline is:

```text
Generated Events
      │
      ▼
NOTE / WAIT Parsing
      │
      ▼
MIDI Timeline Reconstruction
      │
      ▼
MIDI File
```

For example:

```text
("NOTE", 60)
("WAIT", 480)
("NOTE", 64)
```

is reconstructed into MIDI notes separated by a temporal interval.

---

## **10. Experimental Configuration**

The initial experiment uses the following configuration:

| Parameter | Value |
|---|---:|
| MIDI files | Up to 500 |
| Training sequence length | 100 tokens |
| Generation context | 256 tokens |
| Transformer layers | 4 |
| Embedding dimension | 128 |
| Attention heads | 8 |
| Feed-forward dimension | 512 |
| Training epochs | 50 |
| Batch size | 64 |
| Learning rate | 0.0005 |
| Optimizer | Adam |
| Generation horizon | 1000 tokens |
| Temperature | 0.95 |
| Generated compositions | 5 |

The generation process uses stochastic multinomial sampling. Consequently, different random seeds can produce different generated sequences from the same initial prompt.

---

## **11. Project Structure**

The main components of the project are:

```text
Asymmetric-Temporal-LLM/
│
├── preprocess.py
├── train.py
├── model.py
├── agent_orchestrator.py
├── tokens2midi.py
├── plot_utils.py
│
├── data_tokens/
│
├── vocab.pkl
├── music_llm.pth
├── courbe_llm.png
├── requirements.txt
└── README.md
```

### **Main Components**

**`preprocess.py`**

Converts MIDI files into symbolic `NOTE` and `WAIT` event sequences.

**`model.py`**

Defines the `MusicTransformer` architecture, including token embeddings, sinusoidal positional encoding, causal masking, and Transformer layers.

**`train.py`**

Builds the training vocabulary, creates next-token prediction examples, trains the Transformer, and saves the learned model parameters.

**`agent_orchestrator.py`**

Loads the trained model and vocabulary and performs stochastic autoregressive generation with temperature sampling and structural constraints.

**`tokens2midi.py`**

Reconstructs symbolic `NOTE` and `WAIT` events into MIDI files.

**`plot_utils.py`**

Generates training loss and accuracy visualizations.

---

## **12. Installation**

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Asymmetric-Temporal-LLM.git
cd Asymmetric-Temporal-LLM
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

The project relies primarily on:

- PyTorch
- miditoolkit
- mido
- NumPy

---

## **13. Preprocessing and Training**

### **Step 1 — Prepare the MIDI Dataset**

Place the MIDI files in the directory configured in `preprocess.py`:

```text
midi_files/
```

The preprocessing script can process up to 500 MIDI files:

```bash
python preprocess.py
```

The generated symbolic sequences are stored in:

```text
data_tokens/
```

### **Step 2 — Train the Transformer**

Run:

```bash
python train.py
```

The training configuration is:

```text
Sequence length : 100
Epochs          : 50
Batch size      : 64
Learning rate   : 0.0005
Optimizer       : Adam
Loss            : Cross-Entropy
```

At the end of training, the model parameters are saved as:

```text
music_llm.pth
```

The vocabulary is saved as:

```text
vocab.pkl
```

Training loss and accuracy are visualized using `plot_utils.py`.

---

## **14. Generation**

After training, generated compositions can be produced using:

```bash
python agent_orchestrator.py
```

The orchestrator:

1. Loads `vocab.pkl`.
2. Loads the trained weights from `music_llm.pth`.
3. Builds an initial prompt from available `NOTE` tokens.
4. Generates up to 1000 tokens autoregressively.
5. Uses temperature-based multinomial sampling.
6. Applies a constraint against four consecutive `WAIT` or `TIME` tokens.
7. Changes the random seed between generations.
8. Produces five independent MIDI compositions.

The generated files are saved as:

```text
output_llm_1.mid
output_llm_2.mid
output_llm_3.mid
output_llm_4.mid
output_llm_5.mid
```

---

## **15. Results**

The initial experiment was conducted on a dataset containing up to 500 MIDI files.

The Transformer was trained for 50 epochs using a 100-token training sequence.

The generation pipeline produced five independent MIDI compositions, each generated with a horizon of up to 1000 symbolic tokens.

The training process records token-level loss and accuracy and generates a training visualization.

Token-level accuracy should not be interpreted as a direct measure of musical quality.

A more complete evaluation should investigate generation-level metrics such as:

- token-level accuracy;
- training and validation loss;
- repetition rate;
- vocabulary diversity;
- temporal consistency;
- invalid-event rate;
- generated sequence length;
- long-range repetition;
- musical structure and coherence.

---

## **16. Future Improvements**

Several directions could extend the current implementation.

### **Model**

- Add validation and test datasets.
- Introduce learning-rate scheduling.
- Experiment with larger Transformer architectures.
- Experiment with different embedding dimensions.
- Compare different attention implementations.
- Improve the training objective.

### **Data Representation**

- Add note velocity.
- Add note duration.
- Support multiple instruments.
- Develop richer temporal representations.
- Improve the symbolic vocabulary.
- Investigate polyphonic event representations.

### **Generation**

- Compare greedy decoding, Top-K, and Top-P sampling.
- Experiment with different temperature values.
- Introduce repetition penalties.
- Add explicit musical constraints.
- Evaluate long-range generation stability.
- Compare deterministic and stochastic decoding.

### **Evaluation**

- Measure token-level accuracy.
- Measure repetition rate.
- Measure vocabulary diversity.
- Evaluate temporal consistency.
- Measure invalid-event rate.
- Compare generated sequences with baseline approaches.
- Develop objective metrics for generated symbolic music.

### **Engineering**

- Add unit tests.
- Add experiment tracking.
- Add configuration files.
- Containerize the project with Docker.
- Add CI/CD.
- Track model configurations and experiments.

---

## **17. What This Project Demonstrates**

This project explores the intersection of:

```text
MIDI Data Processing
        +
Symbolic Representation
        +
PyTorch
        +
Transformer Architecture
        +
Autoregressive Modeling
        +
Generative AI
        +
Stochastic Generation
```

The main technical skills demonstrated are:

- MIDI data preprocessing
- Event-based symbolic representation
- Temporal sequence modeling
- Vocabulary construction
- PyTorch Transformer implementation
- Sinusoidal positional encoding
- Causal attention masking
- Autoregressive next-token prediction
- Stochastic multinomial sampling
- Generation constraints
- Model checkpointing
- MIDI reconstruction
- Training visualization
- Modular inference architecture

---

## **18. Author**

**Badr Oulgiht**



