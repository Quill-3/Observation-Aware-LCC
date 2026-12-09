"""Tree classifiers and the shared TempCNN baseline."""

from copy import deepcopy

import numpy as np
import torch
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from config import LGBM_PARAMS, LGBM_PATIENCE, N_CLASSES, RF_PARAMS, TEMPCNN_PARAMS, XGB_PARAMS


def fit_tree(classifier, train_x, train_y, val_x, val_y, seed):
    """Fit a tree classifier. LightGBM selects its iteration on validation log loss."""
    if classifier == "rf":
        return RandomForestClassifier(**RF_PARAMS, random_state=seed).fit(train_x, train_y)
    if classifier == "xgboost":
        return XGBClassifier(**XGB_PARAMS, random_state=seed).fit(train_x, train_y)
    if classifier == "lightgbm":
        model = LGBMClassifier(**LGBM_PARAMS, random_state=seed)
        return model.fit(
            train_x, train_y, eval_set=[(val_x, val_y)], eval_metric="multi_logloss",
            callbacks=[early_stopping(LGBM_PATIENCE, verbose=False), log_evaluation(0)],
        )
    raise ValueError(f"Unknown tree classifier: {classifier}")


class TempCNN(nn.Module):
    """Temporal convolutions with unmasked mean pooling over the 12 months."""

    def __init__(self, input_dim):
        super().__init__()
        cfg = TEMPCNN_PARAMS
        hidden, kernel, dropout = cfg["hidden_dim"], cfg["kernel_size"], cfg["dropout"]
        layers = []
        for _ in range(cfg["num_layers"]):
            layers.extend((nn.Conv1d(input_dim, hidden, kernel, padding=kernel // 2),
                           nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(dropout)))
            input_dim = hidden
        self.encoder = nn.Sequential(*layers)

        head = []
        for width in cfg["classifier_hidden_dims"]:
            head.extend((nn.Linear(input_dim, width), nn.GELU(), nn.Dropout(dropout)))
            input_dim = width
        self.classifier = nn.Sequential(*head, nn.Linear(input_dim, N_CLASSES))

    def forward(self, values):
        encoded = self.encoder(values.transpose(1, 2))
        return self.classifier(encoded.mean(dim=-1))


@torch.inference_mode()
def predict_tempcnn(model, values):
    """Return integer class predictions in sample order."""
    model.eval()
    device = next(model.parameters()).device
    values = torch.as_tensor(values, dtype=torch.float32)
    batches = values.split(TEMPCNN_PARAMS["batch_size"])
    return torch.cat([model(batch.to(device)).argmax(dim=1).cpu() for batch in batches]).numpy()


def fit_tempcnn(train_x, train_y, val_x, val_y, seed, device=None):
    """Fit any temporal input variant and retain the best validation Macro-F1 state."""
    cfg = TEMPCNN_PARAMS
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    model = TempCNN(train_x.shape[-1]).to(device)
    dataset = TensorDataset(torch.as_tensor(train_x, dtype=torch.float32),
                            torch.as_tensor(train_y, dtype=torch.long))
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"],
                                 weight_decay=cfg["weight_decay"])
    criterion = nn.CrossEntropyLoss()

    best_state, best_score, wait = None, -np.inf, 0
    for _ in range(cfg["epochs"]):
        model.train()
        for values, labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(values.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
        score = f1_score(val_y, predict_tempcnn(model, val_x), labels=range(N_CLASSES),
                         average="macro", zero_division=0)
        if score > best_score:
            best_state, best_score, wait = deepcopy(model.state_dict()), score, 0
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return model
