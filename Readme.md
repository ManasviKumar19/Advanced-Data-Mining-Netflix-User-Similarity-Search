# Similar User Pair Detection using Similarity Search

## 📘 Overview
This project explores methods for finding **similar pairs of users** based on movie ratings from the **Netflix dataset**.  
Three similarity search techniques are implemented:

1. **Jaccard Similarity**
2. **Cosine Similarity**
3. **Discrete Cosine Similarity**

To efficiently handle high-dimensional data and reduce computational cost, the project applies:
- **Dimensionality reduction** using **Min-Hashing** (for Jaccard) and **Random Projection** (for Cosine and Discrete Cosine).
- **Locality Sensitive Hashing (LSH)** to identify candidate pairs without exhaustive pairwise comparisons.

---

## 🧩 Tasks Overview

### **Task 1: Jaccard Similarity**
- Constructed a **user-movie matrix** stored as a **Compressed Sparse Column (CSC)** matrix.
- Implemented **Min-Hashing** to generate signature matrices.
- Applied **Locality Sensitive Hashing** to find candidate user pairs with matching hash buckets.
- Tuned band/row parameters for best results:
  - Signature length: 100  
  - 20 bands × 5 rows  
- **Best result:** ~0.002% of all pairs identified as similar.

| Seed | Similar Users | Time  |
|------|----------------|-------|
| 0    | 57             | 30 min |
| 500  | 47             | 30 min |
| 2023 | 65             | 30 min |

---

### **Task 2: Cosine Similarity**
- Created a **CSR sparse matrix** representation of the user-movie ratings.
- Each user is represented as a vector of movie ratings.
- Generated a **Random Projection Matrix** (normalized to zero mean and unit variance).
- Created a **Signature Matrix** via dot product between the user-movie and random matrices.
- Divided into **6 bands × 15 rows** and applied **LSH**.
- Calculated cosine similarity using `scipy.spatial.distance.cosine`.
- Used a **similarity threshold of 0.73** to select similar pairs.

| Seed | Similar Users | Time  |
|------|----------------|-------|
| 0    | 122            | 30 min |
| 500  | 130            | 30 min |
| 2023 | 154            | 30 min |

---

### **Task 3: Discrete Cosine Similarity**
- Similar to Cosine Similarity but replaces all non-zero ratings with **1**.
- Creates a **binary user-movie matrix** representing whether a movie was rated.
- Used same projection and hashing approach as Cosine Similarity.

| Seed | Similar Users | Time  |
|------|----------------|-------|
| 0    | 61             | 30 min |
| 500  | 69             | 30 min |
| 2023 | 103            | 30 min |

---

## ⚙️ Technologies Used
- **Python 3**
- **NumPy**
- **SciPy**
- **Sparse Matrix Libraries (CSC, CSR)**
- **Locality Sensitive Hashing (LSH)**
- **Random Projection**

---

## 🚀 How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/similarity-search-netflix.git
   cd similarity-search-netflix
