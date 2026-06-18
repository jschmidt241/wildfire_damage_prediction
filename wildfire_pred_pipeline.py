"""
ML pipeline for wildfire structure damage prediction with spatial features
Final Project, Machine Lerning for Environmental Science
EAS 8803
1 December 2025
John Schmidt

A pipeline for predicting structural damage risk from wildfire events.
Built on California's 2018 Camp Fire as a sample
Outputs model telemetry and analytical figures to a user-specified directory
"""

import os
import sys
import argparse
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.ops import unary_union
import rasterio
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import classification_report, mean_squared_error, r2_score
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings('ignore')


class SpatialFeatureEngineer:
    """constructs spatial features (boundary distance, k nearest neighbors, raster sample) for input points (as gdf)
    
    Args:
        target_crs (str): coordinate reference system to use
    """
    def __init__(self, target_crs="EPSG:26910"):
        self.target_crs = target_crs

    def get_point_dist_to_boundary(self, points_gdf, boundary_gdf):
        """get distance from points to boundary edge
        
        Args:
            points_gdf (GeoDataFrame): point geometry to calculate distance from
            boundary_gdf (GeoDataFrame): polygon geometry to calculate distance to
        """
        points_proj = points_gdf.to_crs(self.target_crs)
        bound_proj = boundary_gdf.to_crs(self.target_crs)
        
        union_boundary = unary_union(bound_proj.geometry).boundary
        points_proj['distance_to_boundary'] = points_proj.geometry.distance(union_boundary)
        return points_proj

    def sample_raster_at_points(self, gdf, raster_path, new_column_name):
        """takes point samples of a continuous raster surface
        
        Args:
            gdf (GeoDataFrame): point geometry to sample at
            raster_path (str): filepath of raster file
            new_column_name (str): name of column where sampled values are stored 
        """
        gdf_proj = gdf.to_crs(self.target_crs)
        coords = [(geom.x, geom.y) for geom in gdf_proj.geometry]
        
        with rasterio.open(raster_path) as src:
            sampled_values = [val[0] for val in src.sample(coords)]
            
        gdf_proj[new_column_name] = sampled_values
        return gdf_proj

    def get_knn_distances(self, gdf, k_list: "list[int]"):
        """gets k-nearest neighbor average, min, and max distances
        
        Args:
            gdf (GeoDataFrame): point geometry to apply knn functions to
            k_list (list[int]): Iterable, for each of which k-nearest neighbor statistics are calculated
        """
        gdf_spatial = gdf.copy()
        coords = np.column_stack([gdf_spatial.geometry.x, gdf_spatial.geometry.y])

        # k-nearest neighbor runs
        for k in k_list:
            nbrs = NearestNeighbors(n_neighbors=k+1, algorithm='ball_tree').fit(coords)
            distances, _ = nbrs.kneighbors(coords)
            
            # Exclude self reference
            distances = distances[:, 1:]
            
            gdf_spatial[f'avg_dist_k{k}'] = distances.mean(axis=1)
            gdf_spatial[f'min_dist_k{k}'] = distances.min(axis=1)
            gdf_spatial[f'max_dist_k{k}'] = distances.max(axis=1)
        
        return gdf_spatial
    
    def get_knn_average_values(self, gdf, k_list: "list[int]", value_cols: "list[str]"):
        """gets k-nearest neighbor average values

        Args:
            gdf (GeoDataFrame): point geometry to apply knn functions to
            k_list (list[int]): Iterable, for each of which k-nearest neighbor values are averaged
            vale_cols (list[str]): Iterable, for each of which values are averaged
        """
        gdf_spatial = gdf.copy()
        coords = np.column_stack([gdf_spatial.geometry.x, gdf_spatial.geometry.y])

        # k-nearest neighbor runs
        for k in k_list:
            nbrs = NearestNeighbors(n_neighbors=k+1, algorithm='ball_tree').fit(coords)
            _, indices = nbrs.kneighbors(coords)

            # Exclude self reference
            indices = indices[:, 1:]
            
            # calculate average for as many columns as are passed into value_cols
            for col in value_cols:
                if col in gdf_spatial.columns:
                    neighbor_vals = gdf_spatial[col].iloc[indices.flatten()].values.reshape(indices.shape)
                    gdf_spatial[f'avg_{col}_k{k}'] = [
                        np.mean(row[np.isfinite(row)]) if len(row[np.isfinite(row)]) > 0 else np.nan 
                        for row in neighbor_vals
                    ]
        return gdf_spatial

    
    def get_radius_density(self, gdf, density_list: "list[int]"):
        """calculates density of points for user-defined radius
        
        Args:
            gdf (GeoDataFrame): point geometry to calculate density for
            density_list (list[int]): Iterable radii, for each of which point density is calculated
        """
        gdf_spatial = gdf.copy()
        coords = np.column_stack([gdf_spatial.geometry.x, gdf_spatial.geometry.y])

        # radius density runs
        for radius in density_list:
            nbrs_radius = NearestNeighbors(radius=radius, algorithm='ball_tree').fit(coords)
            neighbor_counts = nbrs_radius.radius_neighbors(coords, return_distance=False)
            area_sqkm = np.pi * (radius / 1000)**2
            gdf_spatial[f'density_{radius}m'] = [(len(n) - 1) / area_sqkm for n in neighbor_counts]
        
        return gdf_spatial
    
    def get_global_spatial_features(self, gdf):
        """adds spatial features requiring global context (relative coordinates & centroid distance) to input point dataset

        Args:
            gdf (GeoDataFrame): points to calculate global spatial features for
        """
        gdf_spatial = gdf.copy()
        coords = np.column_stack([gdf_spatial.geometry.x, gdf_spatial.geometry.y])
        
        # get relative coordinates
        gdf_spatial['x_coord'] = coords[:, 0]
        gdf_spatial['y_coord'] = coords[:, 1]
        gdf_spatial['x_norm'] = (gdf_spatial['x_coord'] - gdf_spatial['x_coord'].mean()) / gdf_spatial['x_coord'].std()
        gdf_spatial['y_norm'] = (gdf_spatial['y_coord'] - gdf_spatial['y_coord'].mean()) / gdf_spatial['y_coord'].std()

        # geometric centroid 
        gdf_spatial['dist_from_centroid'] = np.sqrt(
            (gdf_spatial.geometry.x - gdf_spatial.geometry.x.mean())**2 + 
            (gdf_spatial.geometry.y - gdf_spatial.geometry.y.mean())**2
        )

        return gdf_spatial


class ModelPipeline:
    """preps and runs classification, regression, and feature importance steps
    
    Args:
        output_dir (str): directory where figures and telemetry is stored
    Attributes:
        telemetry_path (str): filepath of telemetry output file
        scaler (StandardScaler): standardizer object
    """
    
    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.telemetry_path = os.path.join(output_dir, "model_telemetry.txt")
        self.scaler = StandardScaler()
        
        with open(self.telemetry_path, "w") as f:
            f.write("Wildfire damage model telemetry\n")

    def _log(self, text, log=True):
        """prints and adds text to the telemetry file
        
        Args:
            text (str): text to be printed & filed as telemetry
            log (Boolean): whether to log after printing (default True)
        """
        print(text)
        if (log):
            with open(self.telemetry_path, "a") as f:
                f.write(text + "\n")

    def prep_matrices(self, df, feature_cols):
        """fills feature column missing values with column median value 
        TODO: replace with code to impute values using spatial weights matrix
        
        Args:
            df (DataFrame): dataframe containing features to be cleaned
            feature_cols (list[str]): List of column names to be used as features
        """
        X = df[feature_cols].copy().apply(pd.to_numeric, errors='coerce')
        X = X.replace([np.inf, -np.inf], np.nan)

        for col in X.columns:
            X[col] = X[col].fillna(X[col].median())
        return X

    def run_classification(self, X, y):
        """trains and validates a default random forest binary classifier

        Uses 100 max estimators with max-depth of 10 and 70-30 train-test set split 
        Evaluates with 5-fold cross-validation and hold-out test set
        TODO: add simple hyperparameter tuning in next version
        
        Args:
            X (ArrayLike): input predictive features
            y (ArrayLike): input target features
        """
        self._log("Running binary classification (Random Forest)\n")
        X_scaled = self.scaler.fit_transform(X)
        
        kfold = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1), 
                                    X_scaled, y, cv=kfold, scoring='accuracy')
        
        self._log(f"Cross-Validation Accuracy Scores: {cv_scores}\n")
        self._log(f"Mean CV Accuracy: {cv_scores.mean():.3f}\n")
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        X_train_s = self.scaler.fit_transform(X_train)
        X_test_s = self.scaler.transform(X_test)
        
        clf = RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1)
        clf.fit(X_train_s, y_train)
        y_pred = clf.predict(X_test_s)
        
        self._log(f"Hold-out Test Set Accuracy: {clf.score(X_test_s, y_test):.3f}\n")
        self._log(f"Classification Report:\n{classification_report(y_test, y_pred)}\n")
        
        self._save_feature_importance(clf, X.columns)

    def run_regression(self, X, y):
        """trains, validates, and compares default linear and Random Forest regressors

        RF uses 100 max estimators with max-depth of 10 and 70-30 train-test set split 
        Evaluates with 5-fold cross-validation and hold-out test sets

        Args:
            X (ArrayLike): input predictive features
            y (ArrayLike): input target features
        """
        self._log("Running regression analysis, LR and RF\n")
        X_scaled = self.scaler.fit_transform(X)
        kfold = KFold(n_splits=5, shuffle=True, random_state=42)
        
        # baseline Linear regression model
        cv_r2_lr = cross_val_score(LinearRegression(), X_scaled, y, cv=kfold, scoring='r2')
        self._log(f"Linear Regression Mean CV R2: {cv_r2_lr.mean():.3f}\n")
        
        # Random Forest regression model
        rfr = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
        cv_r2_rf = cross_val_score(rfr, X_scaled, y, cv=kfold, scoring='r2')
        self._log(f"Random Forest Regressor Mean CV R2: {cv_r2_rf.mean():.3f}\n")
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        X_train_s = self.scaler.fit_transform(X_train)
        X_test_s = self.scaler.transform(X_test)
        
        rfr.fit(X_train_s, y_train)
        y_pred = rfr.predict(X_test_s)
        self._log(f"RF Regressor Hold-out Test Set R2: {r2_score(y_test, y_pred):.3f}\n")
        self._log(f"RF Regressor Hold-out Test Set RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.3f}\n")

    def _save_feature_importance(self, model, feature_names):
        """generates and writes feature importance graphics to output folder
        
        Args:
            model (Classifier): classifier model whose feature importance is saved
            feature_names (ArrayLike): interpretable names of the features 
        """
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        self._log(f"Top 10 feature importance elements:\n{importance_df.head(10)}\n")
        
        plt.figure(figsize=(10, 6))
        top_features = importance_df.head(15)
        plt.barh(top_features['feature'], top_features['importance'], color='darkgreen')
        plt.xlabel('Importance Value Metric')
        plt.title('Feature Importance Profile', fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        plot_path = os.path.join(self.output_dir, "feature_importance.png")
        plt.savefig(plot_path, dpi=300)
        plt.close()


def main(): 
    #TODO: move input setup into a config file in a future version to support processing multiple fires
    feature_builder = SpatialFeatureEngineer()
    output_dir = r'pipeline_outputs'
    model_pipeline = ModelPipeline(output_dir)
    
    # Reading in and cleaning data for Camp Fire
    print("\nReading input files")
    processed_gdfs = []
    input_paths = [r'data\NO DAMAGE.shp',r'data\PFIS_POSTFIRE_DINS.shp']
    damage_arr = [False,True]
    for path, damaged in zip(input_paths, damage_arr):
        gdf = gpd.read_file(path)
        gdf['damage_status'] = int(damaged)
        processed_gdfs.append(gdf)
    structure_gdf = gpd.GeoDataFrame(pd.concat(processed_gdfs, ignore_index=True), geometry='geometry')

    boundary_gdf = gpd.read_file(r'data\California Fire Perimeters (1950+).shp')
    
    print("\nConstruct spatial features")
    structure_gdf = feature_builder.get_point_dist_to_boundary(structure_gdf, boundary_gdf)
        
    combined_categories = {
        'Single Family Residence Single Story': 'SF_RES_1STORY',
        'Single Family Residence Multi Story':  'SF_RES_MULTISTORY',
        'Multi Family Residence Single Story':  'MF_RES',
        'Multi Family Residence Multi Story':   'MF_RES',
        'Mobile Home Double Wide':              'MOBILE_HOME',
        'Mobile Home Single Wide':              'MOBILE_HOME',
        'Mobile Home Triple Wide':              'MOBILE_HOME',
        'Commercial Building Single Story':     'COMMERCIAL',
        'Commercial Building Multi Story':      'COMMERCIAL',
        'UtilityMiscStructure':                 'UTILITY_MISC', 
        'Motor Home':                           'OTHER_MISC',
        'School':                               'OTHER_MISC',
        'Infrastructure':                       'OTHER_MISC',
        'Church':                               'OTHER_MISC',
        'Mixed Commercial/Residential':         'OTHER_MISC',
        'Agriculture':                          'OTHER_MISC',
        'Hospital':                             'OTHER_MISC',
        'None':                                 'OTHER_MISC'
    }
    
    structure_gdf['struct_type'] = structure_gdf['STRUCTURET'].fillna('None').map(combined_categories).fillna('OTHER_MISC')

    #one-hot encode the structure categories
    structure_dummies = pd.get_dummies(structure_gdf['struct_type'], prefix='struct', drop_first=True)
    structure_gdf = pd.concat([structure_gdf, structure_dummies], axis=1).drop(columns=['STRUCTURET','struct_type'])

    # sample burn probability raster
    burn_prob = r'data\burnprobabilitycamp.tif'
    structure_gdf = feature_builder.sample_raster_at_points(structure_gdf, burn_prob, 'annual_burn_prob')

    # TODO: fine-tune k values and radius values in future version
    # run knn functions
    structure_gdf = feature_builder.get_knn_distances(structure_gdf,[5,10,20])
    structure_gdf = feature_builder.get_knn_average_values(structure_gdf,[5,10,20],['annual_burn_prob'])

    # get densities, currently in 100,200, and 500 meter radius
    structure_gdf = feature_builder.get_radius_density(structure_gdf,[100,200,500])

    # add global features
    structure_gdf = feature_builder.get_global_spatial_features(structure_gdf)

    damage_mapping = {
        'No Damage': 1.,
        'Affected (1-9%)': 2., 
        'Minor (10-25%)': 3.,
        'Major (26-50%)': 4.,
        'Destroyed (>50%)': 5.
    }
    structure_gdf['DAMAGE'] = structure_gdf['DAMAGE'].map(damage_mapping).dropna(subset=['DAMAGE'])


    # exploratory visualizations
    plt.figure(figsize=(8, 6))
    structure_gdf['DAMAGE'].value_counts().sort_index().plot(kind='bar', color='coral')
    plt.title('Damage Level Distribution', fontsize=12, fontweight='bold')
    plt.xlabel('Damage Level')
    plt.ylabel('Count')
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_dir + 'damage_dist.png')

    plt.figure(figsize=(8, 6))
    structure_gdf.boxplot(column='distance_to_boundary', by='DAMAGE')
    plt.suptitle('') 
    plt.title('Distance to Fire by Damage Level', fontsize=12, fontweight='bold')
    plt.xlabel('Damage Level')
    plt.ylabel('Distance to Fire (m)')
    plt.tight_layout()
    plt.savefig(output_dir + 'boundary_dist_by_damage.png')

    plt.figure(figsize=(8, 6))
    damage_levels = sorted(structure_gdf['DAMAGE'].unique())
    bp_medians = [structure_gdf[structure_gdf['DAMAGE'] == d]['annual_burn_prob'].median() for d in damage_levels]

    plt.bar([str(int(d)) for d in damage_levels], bp_medians, color='orange', edgecolor='black')
    plt.title('Median Annual Burn Probability by Damage Level', fontsize=12, fontweight='bold')
    plt.xlabel('Damage Level')
    plt.ylabel('Annual Burn Probability')
    plt.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(output_dir + 'burn_prob_by_damage.png')

    plt.figure(figsize=(10, 6))
    struct_cols = [col for col in structure_gdf.columns if col.startswith('struct_')]
    struct_counts = structure_gdf[struct_cols].sum().sort_values(ascending=True)
    struct_names = [col.replace('struct_', '').replace('_', ' ').title() for col in struct_counts.index]
    plt.barh(struct_names, struct_counts.values, color='steelblue')
    plt.title('Structure Type Counts', fontsize=12, fontweight='bold')
    plt.xlabel('Count')
    plt.tight_layout()
    plt.savefig(output_dir + 'structure_type_class_balance.png')


    numeric_cols = ['DAMAGE', 'damage_status', 'distance_to_boundary', 'annual_burn_prob'] + \
               [col for col in structure_gdf.columns if col.startswith('struct_')]
    corr_data = structure_gdf[numeric_cols].copy()
    correlation = corr_data.corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(correlation, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(correlation.columns)))
    ax.set_yticks(np.arange(len(correlation.columns)))
    ax.set_xticklabels(correlation.columns, rotation=45, ha='right')
    ax.set_yticklabels(correlation.columns)
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Correlation', rotation=270, labelpad=20)

    for i in range(len(correlation.columns)):
        for j in range(len(correlation.columns)):
            text = ax.text(j, i, f'{correlation.iloc[i, j]:.2f}',
                        ha="center", va="center", color="black", fontsize=8)
    
    ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(output_dir + 'correlations.png')


    # setup model pipeline
    all_features = ['distance_to_boundary', 'annual_burn_prob','x_coord', 'y_coord', 'x_norm', 'y_norm', 'dist_from_centroid'] \
                 + [c for c in structure_gdf.columns if c.startswith('struct_')] \
                 + [c for c in structure_gdf.columns if c.startswith('avg')] \
                 + [c for c in structure_gdf.columns if c.startswith('min')] \
                 + [c for c in structure_gdf.columns if c.startswith('max')] \
                 + [c for c in structure_gdf.columns if c.startswith('density')]
    
    # predictors
    X = model_pipeline.prep_matrices(structure_gdf, all_features)

    # classification target
    y_cls = structure_gdf['damage_status'].astype(int)
    # regression target
    y_reg = structure_gdf['DAMAGE']
    
    model_pipeline.run_classification(X, y_cls)
    model_pipeline.run_regression(X, y_reg)

    print('\nfinished')

if __name__ == "__main__":
    main()