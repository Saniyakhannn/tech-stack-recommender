"""
DecodeLabs - Project 3: AI Recommendation Logic
Goal: Build a Tech Stack Recommender using Content-Based Filtering.

Pipeline (4-step ranking pipeline from the brief):
1. Ingestion  - capture user input (minimum 3 skills)
2. Scoring    - convert skills to TF-IDF vectors, calculate cosine similarity
3. Sorting    - rank job roles by similarity score, descending
4. Filtering  - return only the Top-N (3) matches
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_job_roles(csv_path="raw_skills.csv"):
    """
    Load the job roles dataset. Each row has a job_role and a comma-
    separated string of skills associated with that role.
    """
    df = pd.read_csv(csv_path)

    print("=" * 60)
    print("DATASET LOADED")
    print("=" * 60)
    print(f"Number of job roles: {len(df)}")
    print("\nJob roles available:")
    for role in df["job_role"]:
        print(f"  - {role}")

    return df


def get_user_input():
    """
    Step 1: Ingestion.

    Capture the user's skills. The brief requires a MINIMUM of three
    user inputs to ensure enough data density for accurate matching.
    """
    print("\n" + "=" * 60)
    print("STEP 1: INGESTION (Enter your skills)")
    print("=" * 60)
    print("Enter at least 3 skills you have or want to use (comma-separated).")
    print('Example: Python, Cloud Computing, Automation\n')

    while True:
        raw_input_str = input("Your skills: ").strip()
        skills = [s.strip() for s in raw_input_str.split(",") if s.strip()]

        if len(skills) >= 3:
            break
        print(f"You entered {len(skills)} skill(s). Please enter at least 3, separated by commas.")

    user_profile = ", ".join(skills)
    print(f"\nUser profile captured: {skills}")

    return user_profile


def build_vectors(df, user_profile):
    """
    Step 2 (part A): Vectorization.

    Turn every job role's skill list AND the user's skill list into
    TF-IDF vectors using the SAME shared vocabulary. This is critical:
    if the user's skills and the dataset's skills used different
    vocabularies, the similarity math would fail (as explained in the
    brief's "Bridging the Language Barrier" slide).
    """
    # Combine job role skills + user profile into one corpus so the
    # vectorizer learns a single shared vocabulary across all of them
    corpus = df["skills"].tolist() + [user_profile]

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)

    # The last row is the user's vector; everything before it is job roles
    job_role_vectors = tfidf_matrix[:-1]
    user_vector = tfidf_matrix[-1]

    print("\n" + "=" * 60)
    print("STEP 2: SCORING (TF-IDF Vectorization)")
    print("=" * 60)
    print(f"Vocabulary size: {len(vectorizer.get_feature_names_out())} unique terms")

    return job_role_vectors, user_vector


def score_job_roles(df, job_role_vectors, user_vector):
    """
    Step 2 (part B): Scoring.

    Calculate the Cosine Similarity between the user's vector and
    EVERY job role vector. Cosine similarity measures the angle
    between two vectors, so it isn't thrown off by one profile being
    "longer" than another - it only cares about direction/orientation
    of the skills, exactly as described in the brief.

    Score interpretation:
      1.0 = perfectly aligned (very strong match)
      0.0 = no shared characteristics (no overlap at all)
    """
    scores = cosine_similarity(user_vector, job_role_vectors).flatten()

    df = df.copy()
    df["similarity_score"] = scores

    print("\nSimilarity scores (all job roles):")
    for _, row in df.sort_values("similarity_score", ascending=False).iterrows():
        print(f"  {row['job_role']:<28} {row['similarity_score']:.4f}")

    return df


def sort_and_filter(df, top_n=3):
    """
    Step 3: Sorting - rank job roles by similarity score, descending.
    Step 4: Filtering - cut the list down to the Top-N to prevent
            choice overload for the user.
    """
    ranked = df.sort_values("similarity_score", ascending=False)
    top_matches = ranked.head(top_n)

    print("\n" + "=" * 60)
    print(f"STEP 3 & 4: SORTING + FILTERING (Top {top_n} Matches)")
    print("=" * 60)

    return top_matches


def display_recommendations(top_matches):
    """Print the final ranked recommendation list to the user."""
    print("\n" + "=" * 60)
    print("RECOMMENDED CAREER PATHS FOR YOU")
    print("=" * 60)

    if top_matches["similarity_score"].max() == 0:
        print("No meaningful matches found. Try entering skills that are")
        print("closer to common tech roles (e.g., Python, SQL, AWS, Docker).")
        return

    for rank, (_, row) in enumerate(top_matches.iterrows(), start=1):
        match_percent = row["similarity_score"] * 100
        print(f"\n#{rank}: {row['job_role']}")
        print(f"    Match score: {match_percent:.1f}%")
        print(f"    Associated skills: {row['skills']}")


def main():
    df = load_job_roles()
    user_profile = get_user_input()

    job_role_vectors, user_vector = build_vectors(df, user_profile)
    scored_df = score_job_roles(df, job_role_vectors, user_vector)
    top_matches = sort_and_filter(scored_df, top_n=3)

    display_recommendations(top_matches)


if __name__ == "__main__":
    main()