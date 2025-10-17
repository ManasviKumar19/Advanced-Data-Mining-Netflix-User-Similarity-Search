#!/usr/bin/env python
# coding: utf-8

# In[ ]:


## imports
import numpy as np
from scipy import sparse
import math
import sys
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cosine


# In[ ]:


path = str(sys.argv[2])
seed = int(sys.argv[4])
file_name = str(sys.argv[6] + '.txt')


# In[ ]:


print('path is ', path)
print('seed value is ', seed)
print('file name is ', file_name)


# In[ ]:


## JACCARD SIMILARITY


# In[ ]:


def jaccard_sim(pathjs,seedjs,fnamejs):
    def create_sparse_matrix(data):
        user_ratings = {}
        for user_id, movie_id, rating in data:
            if user_id not in user_ratings:
                user_ratings[user_id] = set()
            user_ratings[user_id].add(movie_id)
    
        num_users = max(user_ratings.keys())
        num_movies = max({movie_id for _, movie_id, _ in data})
    
        row_indices = []
        col_indices = []
    
        for user_id, movies in user_ratings.items():
            for movie_id in movies:
                col_indices.append(user_id - 1)
                row_indices.append(movie_id - 1)
    
        sparse_matrix = sparse.csc_matrix((np.ones(len(row_indices), dtype=int), \
                                    (row_indices, col_indices)), shape=(num_movies, num_users), dtype=int)
        
        return sparse_matrix, user_ratings

## defining functions for minhashing
## defining hash and permutiation functions
    def myHash (matrix):
        ## for each column in matrix, return the first position where there is a non-zero value
        ## returns a row vector
        matrix = matrix.tocsr()     ## reset indices
        matrix = matrix.tocsc()
    
        return matrix.indices[matrix.indptr[0:-1]]

    def mypermute (matrix):
        num_rows = matrix.shape[0]
        randomly_permuted_row_indices = np.random.permutation(num_rows)
        return matrix[randomly_permuted_row_indices,:]

    def signature(matrix, n = 100):
        np.random.seed(seedjs)
        sigMatrix = []
        for i in range(n):
            sigMatrix.append(myHash(mypermute(matrix)))
        return np.asarray(sigMatrix)


## defining the jaccard similarity function
    def JaccardSim (matrix, pair):
        ## takes csc matrix, and tuple of candidate pair
        ## returns the Jaccard Similarity between users in the candidate pair
    
        user1index = matrix.indices[matrix.indptr[pair[0]]:matrix.indptr[pair[0] +1]]
        user2index = matrix.indices[matrix.indptr[pair[1]]:matrix.indptr[pair[1] +1]]    
    
        user1data = matrix.data[matrix.indptr[pair[0]]:matrix.indptr[pair[0] +1]]
        user2data = matrix.data[matrix.indptr[pair[1]]:matrix.indptr[pair[1] +1]]
    
        ## remove duplicate values
        col1 = set(user1index)
        col2 = set(user2index)
        
        ## get positions where both columns have data
        intersection = col1.intersection(col2)
        ## get positions where either column has data
        union = col1.union(col2)
    
        ## get the index of the values in matrix.data where both columns have data
        dataPosUser1 = [i for i, value in enumerate(user1index) if value in intersection]
        dataPosUser2 = [i for i, value in enumerate(user2index) if value in intersection]
    
        numSameRatings = len(intersection)
    
        helpVec = user1data[dataPosUser1] - user2data[dataPosUser2] ## check difference in ratings for user1 and user2
        helpVec = helpVec[helpVec != 0]     ## those where rating is not equal
    
        numSameRatings -= len(helpVec)
    
        return  numSameRatings / len(union)


## define function to split signature matrix into blocks of rows
    def split(matrix, bands, rowsperband):
        ## takes a matrix, a number of bands to divide it into, and a number of rows per band
        ## requires b*r > num rows matrix
        ## returns a list of <bands> matrices each with <rowsperband> rows
        matrixList = []
        for b in range(bands-1):      ## from 0 to bands-2
            matrixList.append(matrix[b*rowsperband:(b+1)*rowsperband])
        matrixList.append(matrix[(bands-1)*rowsperband:])
        return matrixList


## define function for hashing signatures into different buckets
    def hashBuckets(matrix):
        ## takes a np matrix
        ## hashes each column into a bucket
        ## returns a dictionary with hash keys and column number values
        hash_dict = {}
        
        workingMatrix = matrix.T            ## transpose because np matrices are row based
    
        for i, column in enumerate(workingMatrix):            ## iterate row wise through workingMatrix (col wise thru matrix)
            if hash(tuple(column)) not in hash_dict.keys():     ## create a new hash key
                hash_dict[hash(tuple(column))] = [i]            ## append position of col in workingMatrix
            else:
                hash_dict[hash(tuple(column))].append(i)        ## add position to existing hash key
        
        return hash_dict


## Define function for Selecting candidate pairs
## candidate pairs hash at least once to the same bucket
    
    def candidate_pairs (hash_dict):
        ## takes a dictionary with hash value keys, and user values
        ## returns a set of sorted candidatePairs
    
        candidatePairs = set()
    
        for hash_val, users in hash_dict.items():
            if len(users)>1:            ## more than 1 value in the hash bucket
                for i, user_1 in enumerate(users):      ## iterate through all users with counter i
                    for user_2 in users[i + 1: ]:       ## iterate through all users after user i
                        pairs_similar_user = candidatePairs.add((user_1,user_2))
        
        return sorted(candidatePairs, key= lambda a:a[0])



## applying the fucntions

## loading the data
    ratingData = np.load(pathjs)
    ratingMatrix, user_ratings = create_sparse_matrix(ratingData)
    
    
    dataSig = signature(ratingMatrix)
    
    ## splitting the signature matrix into bands
    ## and doing the hash bucketing
    
    bucketedMatrices = split(dataSig, bands=20, rowsperband=5)
    
    hashDictList = []
    for i in range(len(bucketedMatrices)):
        hashDictList.append(hashBuckets(bucketedMatrices[i]))
    
    
    ## find candidate pairs for all bands
    
    candidatePairs = set()
    
    for hashDict in hashDictList:
        candidatePairs = candidatePairs.union(candidate_pairs(hashDict))
    
    
    
    ## check all candidate pairs
    ## and write to file
    
    fo = open(fnamejs,'w')
    fo.truncate()
    fo.close()
    
    for pair in candidatePairs:
    
        JSpair = JaccardSim(ratingMatrix,pair=pair)
    
        if JSpair > 0.5:
            fo = open(fo.name, "a")
            fo.write(str(pair[0]) + ',' + str(pair[1])  + '\n')
            fo.close()
    
        
    


# In[ ]:


## COSINE SIMILARITY


# In[ ]:


def cosine_sim(pathcs,seedcs,fnamecs):
    np.random.seed(seedcs)
    ratings_original = np.load(pathcs)
    #Loading the matrix
    user_mat = ratings_original[:,0].astype(int)
    movies_mat = ratings_original[:,1].astype(int)
    ratings_mat= ratings_original[:,2].astype(int)
    user_movie = np.zeros((max(user_mat),max(movies_mat))).astype(int)

    user_movie[user_mat -1 , movies_mat -1 ] = ratings_mat
    sparse_user_movie = csr_matrix(user_movie)
    
    std = 1
    mean = 0
    rand_proj_array = np.random.normal(mean,std,(100,sparse_user_movie.shape[1]))
    norm_rand_proj_array = (rand_proj_array - np.mean(rand_proj_array))/np.std(rand_proj_array)

    array_list = []
    for i in range(len(norm_rand_proj_array)):
        array_list.append(sparse_user_movie.dot(norm_rand_proj_array[i]))
    
    #Forming signature matrix         
    sig_mat = np.array(array_list).T

    ### Splitting the data on the basis of hyperplane
    sig_mat[sig_mat > 0] = 1
    sig_mat[sig_mat <= 0] = -1

    ### Banding for LSH
    band = 6
    cols = 15
    bands_list = []

    for i in range(band):
        bands_list.append(sig_mat[ :,i*cols : (i+1)*cols])

    ### Hashing the bands for each user
    hash_dict = {}
    for i in bands_list:
        for j in range(len(i)):
            if hash(tuple(i[j])) not in hash_dict.keys():
                hash_dict[hash(tuple(i[j]))] = [j]
            else:
                hash_dict[hash(tuple(i[j]))].append(j)



    ### Selecting candidate pairs
    candidate_pairs = set()

    for hash_val,similar_user_pair in hash_dict.items():
        if len(similar_user_pair)>1:
            for ind,user_1 in enumerate(similar_user_pair):
                for user_2 in similar_user_pair[ind + 1:]:
                    pairs_similar_user = candidate_pairs.add((user_1,user_2))

    candidate_pairs_sorted = sorted(candidate_pairs,key= lambda a:a[0])
    
    ### Calculating Cosine Similarity
    similar_user_pair = []
    fo = open(fnamecs,'w')
    fo.truncate()
    fo.close()

    for i in candidate_pairs_sorted:
        u1 = sparse_user_movie[i[0]].toarray()
        u2 = sparse_user_movie[i[1]].toarray()
        sim =  1 - (math.acos(1 - cosine(u1.flatten(),u2.flatten()))*(180/math.pi))/180
        if sim> 0.73:
            fo = open(fo.name, "a")
            fo.write(str(i[0]) + ',' + str(i[1])  + '\n')
            fo.close()
        




# In[ ]:


## DISCRETE COSINE SIMILARITY


# In[ ]:


def dis_cosine_sim(pathdcs,seeddcs,fnamedcs):
    np.random.seed(seeddcs)
    ratings_original = np.load(pathdcs)
    #Loading the matrix
    user_mat = ratings_original[:,0].astype(int)
    movies_mat = ratings_original[:,1].astype(int)
    
    user_movie = np.zeros((max(user_mat),max(movies_mat))).astype(int)

    user_movie[user_mat -1 , movies_mat -1 ] = 1
    sparse_user_movie = csr_matrix(user_movie)
    
    std = 1
    mean = 0
    rand_proj_array = np.random.normal(mean,std,(100,sparse_user_movie.shape[1]))
    norm_rand_proj_array = (rand_proj_array - np.mean(rand_proj_array))/np.std(rand_proj_array)

    array_list = []
    for i in range(len(norm_rand_proj_array)):
        array_list.append(sparse_user_movie.dot(norm_rand_proj_array[i]))
    
    #Forming signature matrix         
    sig_mat = np.array(array_list).T

    ### Splitting the data on the basis of hyperplane
    sig_mat[sig_mat > 0] = 1
    sig_mat[sig_mat <= 0] = -1

    ### Banding for LSH
    band = 6
    cols = 15
    bands_list = []

    for i in range(band):
        bands_list.append(sig_mat[ :,i*cols : (i+1)*cols])

    ### Hashing the bands for each user
    hash_dict = {}
    for i in bands_list:
        for j in range(len(i)):
            if hash(tuple(i[j])) not in hash_dict.keys():
                hash_dict[hash(tuple(i[j]))] = [j]
            else:
                hash_dict[hash(tuple(i[j]))].append(j)



    ### Selecting candidate pairs
    candidate_pairs = set()

    for hash_val,similar_user_pair in hash_dict.items():
        if len(similar_user_pair)>1:
            for ind,user_1 in enumerate(similar_user_pair):
                for user_2 in similar_user_pair[ind + 1:]:
                    pairs_similar_user = candidate_pairs.add((user_1,user_2))

    candidate_pairs_sorted = sorted(candidate_pairs,key= lambda a:a[0])
    
    ### Calculating Cosine Similarity
    similar_user_pair = []
    fo = open(fnamedcs,'w')
    fo.truncate()
    fo.close()

    for i in candidate_pairs_sorted:
        u1 = sparse_user_movie[i[0]].toarray()
        u2 = sparse_user_movie[i[1]].toarray()
        sim =  1 - (math.acos(1 - cosine(u1.flatten(),u2.flatten()))*(180/math.pi))/180
        if sim> 0.73:
            fo = open(fo.name, "a")
            fo.write(str(i[0]) + ',' + str(i[1])  + '\n')
            fo.close()
        




# In[ ]:


if file_name == 'js':
    jaccard_sim(pathjs=path,seedjs=seed,fnamejs=file_name)
elif file_name == 'cs':
    cosine_sim(pathcs=path,seedcs=seed,fnamecs=file_name)
else:
    dis_cosine_sim(pathdcs=path,seeddcs=seed,fnamedcs=file_name)


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




