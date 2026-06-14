import torch
import torch.nn as nn
import torch.optim as optim


class StudentRiskANN(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 3)
        )

    def forward(self, x):
        return self.network(x)


def train_pytorch_ann(X_train, y_train):

    X_tensor = torch.tensor(
        X_train.values,
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        y_train.values,
        dtype=torch.long
    )

    model = StudentRiskANN(
        X_train.shape[1]
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001
    )

    for epoch in range(20):

        optimizer.zero_grad()

        outputs = model(X_tensor)

        loss = criterion(
            outputs,
            y_tensor
        )

        loss.backward()

        optimizer.step()

        if epoch % 5 == 0:

            print(
                f"Epoch {epoch} Loss {loss.item()}"
            )

    torch.save(
        model.state_dict(),
        "models/student_risk_pytorch.pth"
    )

    print(
        "\nPyTorch Model Saved Successfully"
    )

    return model