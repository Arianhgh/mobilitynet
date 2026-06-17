"""
Flow Prediction Module
Implements baseline, XGBoost, and LSTM models for mobility flow prediction
"""

import pandas as pd
import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import pickle
from tqdm import tqdm

# ML libraries
from sklearn.metrics import mean_absolute_error, mean_squared_error
import xgboost as xgb

# Deep learning
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not available - LSTM models will not work")


class FlowDataLoader:
    """Load and prepare flow data for prediction"""
    
    def __init__(self, filepath: str, compressed: bool = False):
        self.filepath = filepath
        self.compressed = compressed
        self.dtype_mapping = {
            'uid': 'uint32', 
            'd': 'uint8', 
            't': 'uint8', 
            'x': 'uint16', 
            'y': 'uint16'
        }
    
    def extract_daily_flows(
        self,
        chunk_size: int = 500_000,
        max_days: int = 75
    ) -> pd.DataFrame:
        """
        Extract daily aggregated flows between grid cells
        
        Returns DataFrame with columns: day, origin_x, origin_y, dest_x, dest_y, flow
        """
        print("Extracting daily flows from trajectory data...")
        
        # Store flows: (day, origin, destination) -> count
        daily_flows = defaultdict(int)
        last_row_per_user = {}
        chunk_num = 0
        
        # Read CSV with optional compression
        read_params = {
            'dtype': self.dtype_mapping,
            'chunksize': chunk_size
        }
        if self.compressed:
            read_params['compression'] = 'gzip'
        
        reader = pd.read_csv(self.filepath, **read_params)
        
        # Use tqdm for progress tracking
        pbar = tqdm(reader, desc="Extracting flows", unit="chunk")
        for chunk in pbar:
            chunk_num += 1
            
            # Process each user
            for uid in chunk['uid'].unique():
                user_data = chunk[chunk['uid'] == uid].sort_values(['d', 't'])
                
                # Handle transition from previous chunk
                if uid in last_row_per_user:
                    prev_row = last_row_per_user[uid]
                    first_row = user_data.iloc[0]
                    
                    if (prev_row['x'] != first_row['x'] or 
                        prev_row['y'] != first_row['y']):
                        day = int(first_row['d'])
                        origin = (int(prev_row['x']), int(prev_row['y']))
                        dest = (int(first_row['x']), int(first_row['y']))
                        daily_flows[(day, origin, dest)] += 1
                
                # Process trips within chunk
                user_data['prev_x'] = user_data['x'].shift(1)
                user_data['prev_y'] = user_data['y'].shift(1)
                user_data['prev_d'] = user_data['d'].shift(1)
                
                trips = user_data[
                    (user_data['x'] != user_data['prev_x']) | 
                    (user_data['y'] != user_data['prev_y'])
                ].iloc[1:]
                
                for _, row in trips.iterrows():
                    day = int(row['d'])
                    origin = (int(row['prev_x']), int(row['prev_y']))
                    dest = (int(row['x']), int(row['y']))
                    daily_flows[(day, origin, dest)] += 1
                
                last_row_per_user[uid] = user_data.iloc[-1]
        
        print(f"Total unique (day, origin, dest) combinations: {len(daily_flows)}")
        
        # Convert to DataFrame
        records = []
        for (day, origin, dest), flow in daily_flows.items():
            if day < max_days:  # Filter days
                records.append({
                    'day': day,
                    'origin_x': origin[0],
                    'origin_y': origin[1],
                    'dest_x': dest[0],
                    'dest_y': dest[1],
                    'flow': flow
                })
        
        df = pd.DataFrame(records)
        print(f"Created flow dataframe with {len(df)} records")
        
        return df
    
    @staticmethod
    def identify_top_edges(
        flow_df: pd.DataFrame,
        n_edges: int = 500
    ) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
        """Identify top N busiest edges by total flow"""
        print(f"Identifying top {n_edges} busiest edges...")
        
        # Aggregate flow across all days
        edge_flow = flow_df.groupby(['origin_x', 'origin_y', 'dest_x', 'dest_y'])['flow'].sum()
        edge_flow = edge_flow.sort_values(ascending=False)
        
        top_edges = [
            ((ox, oy), (dx, dy))
            for (ox, oy, dx, dy) in edge_flow.head(n_edges).index
        ]
        
        print(f"Top edge flow range: {edge_flow.iloc[0]:.0f} to {edge_flow.iloc[n_edges-1]:.0f}")
        return top_edges


class FlowFeatureEngineer:
    """Create features for flow prediction"""
    
    def __init__(
        self,
        flow_df: pd.DataFrame,
        network: Optional[nx.DiGraph] = None,
        partition: Optional[Dict] = None,
        poi_features: Optional[Dict] = None
    ):
        self.flow_df = flow_df
        self.network = network
        self.partition = partition
        self.poi_features = poi_features
    
    def create_features(
        self,
        target_edges: List[Tuple],
        train_days: range,
        predict_days: range,
        lag_days: List[int] = [1, 2, 7]
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Create feature matrix for flow prediction
        
        Args:
            target_edges: List of (origin, destination) tuples to predict
            train_days: Range of days for training features
            predict_days: Range of days to predict
            lag_days: List of lag days for temporal features
        
        Returns:
            features_df: Feature matrix
            target_df: Target values
        """
        print("Engineering features...")
        
        records = []
        
        # Progress tracking for feature creation
        total_samples = len(predict_days) * len(target_edges)
        pbar = tqdm(total=total_samples, desc="Creating features", unit="sample")
        
        for day in predict_days:
            for origin, dest in target_edges:
                pbar.update(1)
                feature_dict = {
                    'day': day,
                    'origin_x': origin[0],
                    'origin_y': origin[1],
                    'dest_x': dest[0],
                    'dest_y': dest[1]
                }
                
                # Temporal features
                feature_dict['day_of_week'] = day % 7
                feature_dict['week_number'] = day // 7
                feature_dict['is_weekend'] = 1 if (day % 7) in [5, 6] else 0
                
                # Lagged flow features
                for lag in lag_days:
                    lag_day = day - lag
                    if lag_day >= 0:
                        lag_flow = self._get_flow(lag_day, origin, dest)
                        feature_dict[f'flow_lag_{lag}'] = lag_flow
                    else:
                        feature_dict[f'flow_lag_{lag}'] = 0
                
                # Rolling statistics (7-day window)
                if day >= 7:
                    past_flows = [
                        self._get_flow(d, origin, dest)
                        for d in range(day - 7, day)
                    ]
                    feature_dict['flow_mean_7d'] = np.mean(past_flows)
                    feature_dict['flow_std_7d'] = np.std(past_flows)
                    feature_dict['flow_max_7d'] = np.max(past_flows)
                else:
                    feature_dict['flow_mean_7d'] = 0
                    feature_dict['flow_std_7d'] = 0
                    feature_dict['flow_max_7d'] = 0
                
                # Network features
                if self.network:
                    feature_dict['origin_in_degree'] = self.network.in_degree(origin)
                    feature_dict['origin_out_degree'] = self.network.out_degree(origin)
                    feature_dict['dest_in_degree'] = self.network.in_degree(dest)
                    feature_dict['dest_out_degree'] = self.network.out_degree(dest)
                    
                    # Edge exists in network
                    feature_dict['edge_in_network'] = 1 if self.network.has_edge(origin, dest) else 0
                
                # Community features
                if self.partition:
                    origin_comm = self.partition.get(origin, -1)
                    dest_comm = self.partition.get(dest, -1)
                    feature_dict['origin_community'] = origin_comm
                    feature_dict['dest_community'] = dest_comm
                    feature_dict['same_community'] = 1 if origin_comm == dest_comm else 0
                
                # Spatial features
                feature_dict['distance'] = np.sqrt(
                    (dest[0] - origin[0])**2 + (dest[1] - origin[1])**2
                )
                
                # POI features (if available)
                if self.poi_features:
                    if origin in self.poi_features:
                        origin_poi = self.poi_features[origin]
                        for i, val in enumerate(origin_poi[:10]):  # Use first 10 POI dims
                            feature_dict[f'origin_poi_{i}'] = val
                    
                    if dest in self.poi_features:
                        dest_poi = self.poi_features[dest]
                        for i, val in enumerate(dest_poi[:10]):
                            feature_dict[f'dest_poi_{i}'] = val
                
                # Target (actual flow)
                actual_flow = self._get_flow(day, origin, dest)
                feature_dict['target'] = actual_flow
                
                records.append(feature_dict)
        
        pbar.close()
        
        df = pd.DataFrame(records)
        
        # Separate features and target
        target_col = 'target'
        feature_cols = [c for c in df.columns if c != target_col]
        
        features_df = df[feature_cols]
        target_df = df[[target_col]]
        
        print(f"Created {len(features_df)} samples with {len(feature_cols)} features")
        
        return features_df, target_df
    
    def _get_flow(self, day: int, origin: Tuple, dest: Tuple) -> float:
        """Get flow for specific day and edge"""
        mask = (
            (self.flow_df['day'] == day) &
            (self.flow_df['origin_x'] == origin[0]) &
            (self.flow_df['origin_y'] == origin[1]) &
            (self.flow_df['dest_x'] == dest[0]) &
            (self.flow_df['dest_y'] == dest[1])
        )
        
        result = self.flow_df[mask]['flow']
        return result.iloc[0] if len(result) > 0 else 0.0


class BaselineModel:
    """Historical average baseline model"""
    
    def __init__(self, day_of_week: bool = True):
        self.day_of_week = day_of_week
        self.averages = {}
    
    def fit(self, features_df: pd.DataFrame, target_df: pd.DataFrame):
        """Learn historical averages"""
        print("Training baseline model (historical averaging)...")
        
        df = features_df.copy()
        df['target'] = target_df['target'].values
        
        if self.day_of_week:
            # Average by edge and day of week
            group_cols = ['origin_x', 'origin_y', 'dest_x', 'dest_y', 'day_of_week']
        else:
            # Average by edge only
            group_cols = ['origin_x', 'origin_y', 'dest_x', 'dest_y']
        
        averages = df.groupby(group_cols)['target'].mean().to_dict()
        self.averages = averages
        
        print(f"Learned {len(averages)} average values")
    
    def predict(self, features_df: pd.DataFrame) -> np.ndarray:
        """Predict using historical averages"""
        predictions = []
        
        for _, row in features_df.iterrows():
            if self.day_of_week:
                key = (
                    row['origin_x'], row['origin_y'],
                    row['dest_x'], row['dest_y'],
                    row['day_of_week']
                )
            else:
                key = (
                    row['origin_x'], row['origin_y'],
                    row['dest_x'], row['dest_y']
                )
            
            pred = self.averages.get(key, 0.0)
            predictions.append(pred)
        
        return np.array(predictions)


class XGBoostFlowModel:
    """XGBoost regression model for flow prediction"""
    
    def __init__(self, params: Optional[Dict] = None):
        if params is None:
            params = {
                'objective': 'reg:squarederror',
                'max_depth': 6,
                'learning_rate': 0.1,
                'n_estimators': 100,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42
            }
        self.params = params
        self.model = None
        self.feature_importance = None
    
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.DataFrame,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.DataFrame] = None
    ):
        """Train XGBoost model"""
        print("Training XGBoost model...")
        
        # Drop non-numeric columns
        numeric_cols = X_train.select_dtypes(include=[np.number]).columns
        X_train_numeric = X_train[numeric_cols]
        
        # Create and train model
        self.model = xgb.XGBRegressor(**self.params)
        
        if X_val is not None and y_val is not None:
            X_val_numeric = X_val[numeric_cols]
            eval_set = [(X_train_numeric, y_train['target']), (X_val_numeric, y_val['target'])]
            self.model.fit(
                X_train_numeric,
                y_train['target'],
                eval_set=eval_set,
                verbose=False
            )
        else:
            self.model.fit(X_train_numeric, y_train['target'])
        
        # Store feature importance
        self.feature_importance = pd.DataFrame({
            'feature': numeric_cols,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("XGBoost training complete!")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions"""
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_cols]
        return self.model.predict(X_numeric)
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Get top N most important features"""
        return self.feature_importance.head(top_n)


class LSTMFlowModel(nn.Module if TORCH_AVAILABLE else object):
    """LSTM model for flow prediction"""
    
    def __init__(
        self,
        sequence_length: int = 7,
        num_features: int = 10,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2
    ):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for LSTM model")
        
        super(LSTMFlowModel, self).__init__()
        
        self.sequence_length = sequence_length
        self.hidden_size = hidden_size
        
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
    
    def forward(self, x):
        # x shape: (batch, sequence_length, features)
        lstm_out, _ = self.lstm(x)
        
        # Use last time step
        last_output = lstm_out[:, -1, :]
        
        # Predict flow
        prediction = self.fc(last_output)
        return prediction


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model"
) -> Dict[str, float]:
    """Calculate evaluation metrics"""
    
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # MAPE (avoid division by zero)
    mask = y_true > 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = np.nan
    
    metrics = {
        'model': model_name,
        'MAE': mae,
        'RMSE': rmse,
        'MAPE': mape
    }
    
    print(f"\n{model_name} Performance:")
    print(f"  MAE:  {mae:.2f}")
    print(f"  RMSE: {rmse:.2f}")
    print(f"  MAPE: {mape:.2f}%")
    
    return metrics


if __name__ == '__main__':
    # Example pipeline
    print("=" * 80)
    print("FLOW PREDICTION PIPELINE")
    print("=" * 80)
    
    # 1. Load and prepare data
    loader = FlowDataLoader('yjmob100k-dataset1.csv.gz')
    flow_df = loader.extract_daily_flows()
    flow_df.to_csv('daily_flows.csv', index=False)
    
    # 2. Identify top edges
    top_edges = loader.identify_top_edges(flow_df, n_edges=500)
    
    # 3. Load network and partition (if available)
    try:
        with open('network_full.pkl', 'rb') as f:
            network = pickle.load(f)
        with open('partition_full.pkl', 'rb') as f:
            partition = pickle.load(f)
    except FileNotFoundError:
        print("Network/partition files not found, continuing without them")
        network = None
        partition = None
    
    # 4. Create features
    engineer = FlowFeatureEngineer(flow_df, network, partition)
    
    # Split data: train (1-60), val (61-70), test (71-75)
    X_train, y_train = engineer.create_features(
        top_edges, range(60), range(1, 61)
    )
    X_val, y_val = engineer.create_features(
        top_edges, range(70), range(61, 71)
    )
    X_test, y_test = engineer.create_features(
        top_edges, range(75), range(71, 76)
    )
    
    print(f"\nDataset sizes:")
    print(f"  Train: {len(X_train)}")
    print(f"  Val:   {len(X_val)}")
    print(f"  Test:  {len(X_test)}")
    
    # 5. Train and evaluate models
    results = []
    
    # Baseline
    baseline = BaselineModel(day_of_week=True)
    baseline.fit(X_train, y_train)
    y_pred_baseline = baseline.predict(X_test)
    metrics_baseline = evaluate_predictions(
        y_test['target'].values,
        y_pred_baseline,
        "Baseline (Historical Average)"
    )
    results.append(metrics_baseline)
    
    # XGBoost
    xgb_model = XGBoostFlowModel()
    xgb_model.fit(X_train, y_train, X_val, y_val)
    y_pred_xgb = xgb_model.predict(X_test)
    metrics_xgb = evaluate_predictions(
        y_test['target'].values,
        y_pred_xgb,
        "XGBoost"
    )
    results.append(metrics_xgb)
    
    # Print feature importance
    print("\nTop 10 Most Important Features:")
    print(xgb_model.get_feature_importance(10))
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv('prediction_results.csv', index=False)
    
    print("\n✓ Flow prediction complete!")
    print(f"\nResults saved to prediction_results.csv")

