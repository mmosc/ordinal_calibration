"""Build sparse user×item matrices from interaction DataFrames."""
import numpy as np
from scipy.sparse import csr_matrix


def build_ratings_matrix(ratings_df, user_col='UserID', item_col='MovieID',
                         rating_col='Rating', user_index_map=None, item_index_map=None):
    if user_index_map is None:
        unique_users = sorted(ratings_df[user_col].unique())
        user_index_map = {uid: i for i, uid in enumerate(unique_users)}
    if item_index_map is None:
        unique_items = sorted(ratings_df[item_col].unique())
        item_index_map = {iid: i for i, iid in enumerate(unique_items)}
    user_indices = ratings_df[user_col].map(user_index_map).values
    item_indices = ratings_df[item_col].map(item_index_map).values
    ratings = ratings_df[rating_col].values
    n_users, n_items = len(user_index_map), len(item_index_map)
    ratings_matrix = csr_matrix((ratings, (user_indices, item_indices)), shape=(n_users, n_items))
    return ratings_matrix, user_index_map, item_index_map
