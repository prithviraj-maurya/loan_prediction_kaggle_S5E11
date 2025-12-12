import torch
import pandas as pd
import numpy as np
from sklearn import preprocessing
from sklearn import metrics
import config

TARGET = "income"
target_mapping = {"<=50K": 0, ">50K": 1}

class NeuralNetworkModel(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(NeuralNetworkModel, self).__init__()
        self.fc1 = torch.nn.Linear(input_size, hidden_size)
        self.batchnorm1 = torch.nn.BatchNorm1d(hidden_size)
        self.relu = torch.nn.ReLU()
        self.dropout = torch.nn.Dropout(0.5)
        self.batchnorm2 = torch.nn.BatchNorm1d(hidden_size)
        self.fc2 = torch.nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.fc1(x)
        x = self.batchnorm1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.batchnorm2(x)
        x = self.fc2(x)
        return x
    
    # Renamed from 'train' to 'fit' to avoid overriding nn.Module.train()
    def fit(self, train_loader, num_epochs=5):
        self.train() # Set model to training mode (enables Dropout/BatchNorm)
        
        optimizer = torch.optim.Adam(self.parameters(), lr=0.001)
        criterion = torch.nn.CrossEntropyLoss()
        
        for epoch in range(num_epochs):
            for inputs, labels in train_loader:
                outputs = self.forward(inputs)
                loss = criterion(outputs, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            # Optional: Print loss occasionally
            if (epoch+1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

    def predict_proba(self, test_loader):
        self.eval() # Set model to evaluation mode (disables Dropout/BatchNorm)
        all_probs = []
        
        with torch.no_grad():
            for inputs, _ in test_loader: # We don't need labels for prediction
                outputs = self.forward(inputs)
                # Apply softmax to get probabilities (needed for AUC)
                probs = torch.softmax(outputs, dim=1)
                all_probs.append(probs)
        
        # Concatenate all batches
        return torch.cat(all_probs).numpy()
    

def run(fold):
    # read the adults.csv file
    df = pd.read_csv(config.TRAINING_FILE)

    features = [f for f in df.columns if f not in ("id", "income", "kfold")]

    num_cols = [col for col in features if df[col].dtype in ("int64", "float64")]
    cat_cols = [col for col in features if col not in num_cols]
    
    df["label"] = df[TARGET].map(target_mapping)
    
    for col in cat_cols:
        df[col] = df[col].astype(str).fillna("NONE")
        
    train_df = df[df.kfold != fold].reset_index(drop=True)
    valid_df = df[df.kfold == fold].reset_index(drop=True)

    for col in cat_cols:
        lbl = preprocessing.LabelEncoder()
        lbl.fit(df[col].values)
        train_df[col] = lbl.transform(train_df[col].values)
        valid_df[col] = lbl.transform(valid_df[col].values)
        
    x_train = train_df[features].values
    y_train = train_df.label.values
    x_valid = valid_df[features].values
    y_valid = valid_df.label.values

    # --- FIX: Create DataLoaders for BOTH training and validation ---
    train_dataset = torch.utils.data.TensorDataset(
        torch.tensor(x_train, dtype=torch.float32), 
        torch.tensor(y_train, dtype=torch.long)
    )
    
    # ADD drop_last=True HERE
    train_loader = torch.utils.data.DataLoader(
        train_dataset, 
        batch_size=32, 
        shuffle=True, 
        drop_last=True 
    )

    valid_dataset = torch.utils.data.TensorDataset(
        torch.tensor(x_valid, dtype=torch.float32), 
        torch.tensor(y_valid, dtype=torch.long)
    )
    
    # You do NOT need drop_last=True for validation/testing
    # because the model will be in eval() mode, where it uses 
    # stored running stats instead of batch stats.
    valid_loader = torch.utils.data.DataLoader(
        valid_dataset, 
        batch_size=32, 
        shuffle=False
    )
    # ---------------------------------------------------------------

    model = NeuralNetworkModel(input_size=len(features), hidden_size=5, output_size=2)
    
    # Call the renamed fit method with the loader
    model.fit(train_loader)
    
    # Get probabilities for class 1
    preds = model.predict_proba(valid_loader)[:, 1]
    
    auc = metrics.roc_auc_score(y_valid, preds)
    print(f"Fold={fold}, AUC={auc}")


if __name__ == "__main__":
    for i in range(5):
        run(fold=i)