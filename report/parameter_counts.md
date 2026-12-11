# Manual trainable parameter counts

The 50 encoded features comprise 20 profile, 7 finance, and 23 campaign
features. The MLP reads all 50 features as a flat vector. The CNN and
RNN read the same information as three rows of 23 features each, with
zeros filling unused positions. Each row represents a field group from
one customer contact record.

All three models end with a 16-unit hidden layer and one sigmoid output.
The output gives the model's score for a subscription. Input, activation,
dropout, and flatten operations add zero trainable parameters.

| Model | Trainable layer | Weights and biases | Parameters |
| --- | --- | --- | ---: |
| MLP | Dense, 50 inputs to 32 units | (50 + 1) × 32 | 1,632 |
| MLP | Dense, 32 inputs to 16 units | (32 + 1) × 16 | 528 |
| MLP | Dense, 16 inputs to 1 sigmoid unit | (16 + 1) × 1 | 17 |
| **MLP total** | | 1,632 + 528 + 17 | **2,177** |
| CNN | Conv1D, kernel width 2, 23 channels, 16 filters | (2 × 23 + 1) × 16 | 752 |
| CNN | Dense, 32 inputs to 16 units | (32 + 1) × 16 | 528 |
| CNN | Dense, 16 inputs to 1 sigmoid unit | (16 + 1) × 1 | 17 |
| **CNN total** | | 752 + 528 + 17 | **1,297** |
| RNN | SimpleRNN, 23 input features and 24 recurrent units | 23 × 24 + 24 × 24 + 24 | 1,152 |
| RNN | Dense, 24 inputs to 16 units | (24 + 1) × 16 | 400 |
| RNN | Dense, 16 inputs to 1 sigmoid unit | (16 + 1) × 1 | 17 |
| **RNN total** | | 1,152 + 400 + 17 | **1,569** |

With a kernel width of two and valid convolution, the CNN combines
profile with finances in the first window and finances with campaign in
the second. The same 16 filters apply to both windows. Flatten combines
the two sets of 16 filter outputs into 32 inputs for the hidden layer.

The SimpleRNN reuses one input matrix, one recurrent matrix, and one
bias vector at each of its three steps. It passes the final 24-unit state
to the hidden layer.

The project builds each model with the fitted input shape. Its Keras
`count_params()` and the sum of its trainable weight sizes both match
the manual totals above.
