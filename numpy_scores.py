# Task 1 — Generate and Inspect the Data Using numpy.random.seed(42), generate a 2D NumPy array called scores of shape (5, 4) representing 5 students and 4 subjects, filled with random integers between 50 and 100 (inclusive). Then extract and print the following:
# The score of the 3rd student in the 2nd subject
# All scores of the last 2 students (all subjects)
# All scores for the first 3 students in subjects 2 and 3 only
import numpy as np

np.random.seed(42)

scores = np.random.randint(50, 101, size=(5, 4))
print(scores)

print(scores[2, 1])

print(scores[0:3, 1:3])

# Task 2 — Analyze with Broadcasting Using the scores array from Task 1, perform the following without any Python loops:
# Compute the column-wise mean (average score per subject), rounded to 2 decimal places
# Add a curve to the scores by adding [5, 3, 7, 2] to every student's row (one value per subject) using broadcasting, storing the result in curved_scores — ensure no score exceeds 100 after curving
# Compute the row-wise max of curved_scores (best subject score per student)

col_mean = np.round(scores.mean(axis=0), 2)
print(col_mean)

curve = np.array([5, 3, 7, 2])

curved_scores = scores + curve

curved_scores = np.clip(curved_scores, None, 100)
print(curved_scores)

row_max = curved_scores.max(axis=1)
print(row_max)

# Task 3 — Normalize and Identify Using curved_scores from Task 2:
# Normalize each student's scores to a 0–1 scale using min-max normalization per row: (score - row_min) / (row_max - row_min). The result should be a 2D array of the same shape
# Using the normalized array, identify and print the student index (row) and subject index (column) of the single highest value across the entire array
# Finally, extract all scores from curved_scores that are strictly above 90 as a 1D array using boolean masking

row_min = curved_scores.min(axis=1, keepdims=True)
row_max = curved_scores.max(axis=1, keepdims=True)

normalized = (curved_scores - row_min) / (row_max - row_min)
print(normalized)

flat_index = np.argmax(normalized)
student_idx, subject_idx = np.unravel_index(flat_index, normalized.shape)

print(student_idx, subject_idx)

high_scores = curved_scores[curved_scores > 90]
print(high_scores)