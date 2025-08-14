import torch
import pandas as pd
from dataset import NIRDataset
from model.multi_scale_model import MultiScaleModel

# Load the trained model with checkpoint
def load_model(checkpoint_path, input_size=768, device='cpu'):
    model = MultiScaleModel(input_size)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)
    model.eval()  # Set the model to evaluation mode
    return model

# Predict function
def predict(model, dataloader, device='cpu'):
    model.eval()  # Set the model to evaluation mode
    predictions = []
    with torch.no_grad():  # Disable gradient calculation for inference
        for X, _ in dataloader:
            X = X.to(device)
            preds = model(X)
            predictions.extend(preds.cpu().numpy())
    return predictions

if __name__ == "__main__":
    # Load the test dataset (you can modify this to load any new data)
    test_csv_path = './data/test.csv'  # Path to your test data CSV file
    target_column = 'K2O_AL'  # Column to predict (change if necessary)                        # CHANGE HERE
    
    # Create a dataset and dataloader
    testset = NIRDataset(test_csv_path, target_column)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=500, shuffle=False, num_workers=1)
    
    # Load the model
    checkpoint_path = './checkpoint/MLP_K2O_AL_best.pt'  # Path to your saved checkpoint      # CHANGE HERE
    model = load_model(checkpoint_path, input_size=768, device='cpu')

    # Predict
    predictions = predict(model, test_loader, device='cpu')

    # Convert predictions to a DataFrame and save to CSV
    df_test = pd.read_csv(test_csv_path)
    df_test['Predicted_K2O_AL'] = predictions                                                  # CHANGE HERE
    df_test.to_csv('./data/test_predictions_'  + target_column + '.csv', index=False)
    
    print('Predictions saved to ./data/test_predictions_'  + target_column + '.csv')

    