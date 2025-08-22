# streamlit_prediction_app_with_summary.py
import streamlit as st
import pandas as pd
import numpy as np
from math import exp, factorial

# --- Configuration ---
DATA_FILE = 'Data_With_XG_And_Precalculated_H2H_Scores_Columns_Safe_v2.csv'
BEST_N_FILE = 'ANALYZED_BEST_N_ALL_MethodA_H2H_From_Precalc_CUMULATIVE.csv' # Assuming this file exists and contains the best N data
MAX_GOALS = 9
N_MAX_STORED = 25 # Must match the N used in pre-calculation

# --- Helper Functions ---

@st.cache_data
def load_data():
    """Load the main data and best N data."""
    try:
        df_data = pd.read_csv(DATA_FILE)
        df_best_n = pd.read_csv(BEST_N_FILE)
        # Create a lookup dictionary for best N
        best_n_dict = df_best_n.set_index('League').to_dict('index')
        return df_data, df_best_n, best_n_dict
    except FileNotFoundError as e:
        st.error(f"Error loading data files: {e}")
        st.stop()
    except Exception as e:
        st.error(f"An unexpected error occurred while loading  {e}")
        st.stop()

def poisson_probability(k, rate):
    """Calculates the Poisson probability P(k; rate)."""
    if rate < 0 or k < 0 or not isinstance(k, int):
        return 0.0
    try:
        # Using scipy for better numerical stability if available
        from scipy.special import factorial as sp_factorial, xlogy
        log_prob = xlogy(k, rate) - rate - np.log(sp_factorial(k))
        return np.exp(log_prob)
    except ImportError:
        try:
            return (exp(-rate) * (rate ** k)) / factorial(k)
        except OverflowError:
            return 0.0

def calculate_scores_method_a_h2h_cached(lambda_home, lambda_away, n_max=N_MAX_STORED):
    """
    Calculates score probabilities using H2H XG and selects up to n_max scores
    based on the closest distance to the average probability reference.
    This mimics the pre-calculation logic but for specific XG values.
    Returns a list of lists, where index i contains the top (i+1) selected scores.
    Each score is represented as a dict: {'score': (i, j), 'prob': prob, 'distance': distance}
    """
    max_goals = MAX_GOALS
    # Calculate individual goal probabilities
    prob_home = [poisson_probability(i, lambda_home) for i in range(max_goals + 1)]
    prob_away = [poisson_probability(j, lambda_away) for j in range(max_goals + 1)]

    # Calculate score probabilities
    score_probs = {}
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            score_probs[(i, j)] = prob_home[i] * prob_away[j]

    # Calculate reference value (as per original prompt)
    sum_of_max_probs = (max(prob_home) + max(prob_away)) / 9

    # Calculate distances and create list
    scores_with_dist = []
    for (i, j), prob in score_probs.items():
        distance = abs(prob - sum_of_max_probs)
        scores_with_dist.append({'score': (i, j), 'prob': prob, 'distance': distance})

    # Sort by distance
    scores_with_dist.sort(key=lambda x: x['distance'])
    
    # Return a list of lists for N=1 to n_max
    return [scores_with_dist[:n] for n in range(1, n_max + 1)]

# --- Prediction Methods ---

def predict_over_under_n(scores_probs_list):
    """Predicts Over/Under 2.5 goals using a list of tuples [((home, away), prob_percent)]."""
    prob_over = sum(prob for (home, away), prob in scores_probs_list if (home + away) > 2.5)
    prob_under = sum(prob for (home, away), prob in scores_probs_list if (home + away) <= 2.5)
    return "Over" if prob_over > prob_under else "Under"

def predict_hda_simple_n(scores_probs_list):
    """Predicts H/D/A using simple sum of goals from a list of tuples [((home, away), prob_percent)]."""
    sum_home_goals = sum(home for (home, _), _ in scores_probs_list)
    sum_away_goals = sum(away for (_, away), _ in scores_probs_list)
    if sum_home_goals > sum_away_goals:
        return "H"
    elif sum_home_goals == sum_away_goals:
        return "D"
    else:
        return "A"

def predict_hda_weighted_n(scores_probs_list):
    """Predicts H/D/A using probability-weighted sum of goals from a list of tuples [((home, away), prob_percent)]."""
    # Probabilities are passed as percentages, so divide by 100 for weighting
    weighted_sum_home = sum(home * (prob / 100.0) for (home, _), prob in scores_probs_list)
    weighted_sum_away = sum(away * (prob / 100.0) for (_, away), prob in scores_probs_list)
    if weighted_sum_home > weighted_sum_away:
        return "H"
    elif abs(weighted_sum_home - weighted_sum_away) < 1e-10: # Handle potential float equality
        return "D"
    else:
        return "A"

# --- Streamlit App ---

def main():
    st.set_page_config(page_title="Football Prediction App", layout="wide")
    st.title("Football Prediction App (Method A - H2H XG)")

    # Load data
    df_data, df_best_n, best_n_dict = load_data()

    # --- Sidebar for Summary/Memo ---
    st.sidebar.header("Analysis Summary")
    st.sidebar.write("Best N for Method A (H2H XG) by League and Market:")
    st.sidebar.dataframe(df_best_n, hide_index=True)
    
    # --- NEW SECTION: Detailed Analysis Results Summary ---
    st.sidebar.header("Detailed Analysis Results Summary")
    st.sidebar.markdown("""
    **📍 La Liga Spain**
      - 🏆 Best Over/Under 2.5 Accuracy: **73.16%** (N=15)
      - 🏆 Best HDA Simple Accuracy: **63.55%** (N=5)
      - 🏆 Best HDA Weighted Accuracy: **64.47%** (N=20)

    **📍 Serie A**
      - 🏆 Best Over/Under 2.5 Accuracy: **73.35%** (N=20)
      - 🏆 Best HDA Simple Accuracy: **64.36%** (N=5)
      - 🏆 Best HDA Weighted Accuracy: **64.85%** (N=19)

    **📍 Bundesliga 1**
      - 🏆 Best Over/Under 2.5 Accuracy: **76.23%** (N=22)
      - 🏆 Best HDA Simple Accuracy: **66.01%** (N=13)
      - 🏆 Best HDA Weighted Accuracy: **67.40%** (N=20)

    **📍 Championship**
      - 🏆 Best Over/Under 2.5 Accuracy: **78.22%** (N=15)
      - 🏆 Best HDA Simple Accuracy: **66.67%** (N=8)
      - 🏆 Best HDA Weighted Accuracy: **69.29%** (N=19)

    **📍 Superliga**
      - 🏆 Best Over/Under 2.5 Accuracy: **66.82%** (N=20)
      - 🏆 Best HDA Simple Accuracy: **55.42%** (N=13)
      - 🏆 Best HDA Weighted Accuracy: **55.98%** (N=5)

    **📍 Eredivisie**
      - 🏆 Best Over/Under 2.5 Accuracy: **75.49%** (N=22)
      - 🏆 Best HDA Simple Accuracy: **67.57%** (N=5)
      - 🏆 Best HDA Weighted Accuracy: **68.63%** (N=5)

    **📍 Jupiler League**
      - 🏆 Best Over/Under 2.5 Accuracy: **70.95%** (N=22)
      - 🏆 Best HDA Simple Accuracy: **63.51%** (N=13)
      - 🏆 Best HDA Weighted Accuracy: **63.11%** (N=8)

    **📍 Liga I Portugal**
      - 🏆 Best Over/Under 2.5 Accuracy: **75.25%** (N=7)
      - 🏆 Best HDA Simple Accuracy: **68.71%** (N=5)
      - 🏆 Best HDA Weighted Accuracy: **70.42%** (N=5)

    **📍 Liga MX**
      - 🏆 Best Over/Under 2.5 Accuracy: **64.76%** (N=22)
      - 🏆 Best HDA Simple Accuracy: **55.70%** (N=5)
      - 🏆 Best HDA Weighted Accuracy: **55.50%** (N=19)

    **📍 Ligue 1 France**
      - 🏆 Best Over/Under 2.5 Accuracy: **72.16%** (N=22)
      - 🏆 Best HDA Simple Accuracy: **63.34%** (N=13)
      - 🏆 Best HDA Weighted Accuracy: **63.92%** (N=5)

    **📍 Premier League**
      - 🏆 Best Over/Under 2.5 Accuracy: **74.41%** (N=22)
      - 🏆 Best HDA Simple Accuracy: **66.45%** (N=5)
      - 🏆 Best HDA Weighted Accuracy: **67.43%** (N=8)

    **📍 Scotland Premier League**
      - 🏆 Best Over/Under 2.5 Accuracy: **65.24%** (N=25)
      - 🏆 Best HDA Simple Accuracy: **59.98%** (N=12)
      - 🏆 Best HDA Weighted Accuracy: **59.98%** (N=12)

    **📍 Serie A Italy**
      - 🏆 Best Over/Under 2.5 Accuracy: **73.16%** (N=15)
      - 🏆 Best HDA Simple Accuracy: **63.95%** (N=5)
      - 🏆 Best HDA Weighted Accuracy: **64.87%** (N=4)

    **📍 Torneo De La Liga Profesional**
      - 🏆 Best Over/Under 2.5 Accuracy: **75.65%** (N=22)
      - 🏆 Best HDA Simple Accuracy: **58.19%** (N=5)
      - 🏆 Best HDA Weighted Accuracy: **59.82%** (N=19)

    **📍 Turkey Ligi 1**
      - 🏆 Best Over/Under 2.5 Accuracy: **79.95%** (N=15)
      - 🏆 Best HDA Simple Accuracy: **70.78%** (N=5)
      - 🏆 Best HDA Weighted Accuracy: **72.69%** (N=5)

    **📍 La Liga 2 Spain**
      - 🏆 Best Over/Under 2.5 Accuracy: **81.39%** (N=22)
      - 🏆 Best HDA Simple Accuracy: **68.94%** (N=5)
      - 🏆 Best HDA Weighted Accuracy: **72.46%** (N=19)

    **📍 Ligue 2 France**
      - 🏆 Best Over/Under 2.5 Accuracy: **80.33%** (N=15)
      - 🏆 Best HDA Simple Accuracy: **67.52%** (N=5)
      - 🏆 Best HDA Weighted Accuracy: **69.94%** (N=19)

    **📍 Serie B Italy**
      - 🏆 Best Over/Under 2.5 Accuracy: **84.60%** (N=15)
      - 🏆 Best HDA Simple Accuracy: **70.31%** (N=5)
      - 🏆 Best HDA Weighted Accuracy: **74.26%** (N=19)
    """)
    # --- END OF NEW SECTION ---
    
    st.sidebar.header("Notes/Memo")
    user_notes = st.sidebar.text_area("Record your thoughts or results here:", height=150)

    # --- Main Content ---
    st.header("Make a Prediction")

    # --- Mode Selection ---
    mode = st.radio("Choose Input Method:", ("Manual XG Entry", "Load Match from Data"))

    xg_home_h2h = None
    xg_away_h2h = None
    selected_league = None
    match_info = {}

    if mode == "Manual XG Entry":
        st.subheader("Enter H2H XG Values")
        col1, col2 = st.columns(2)
        with col1:
            xg_home_h2h = st.number_input("Home Team H2H XG (λ)", min_value=0.0, value=1.5, step=0.1)
        with col2:
            xg_away_h2h = st.number_input("Away Team H2H XG (μ)", min_value=0.0, value=1.0, step=0.1)
        
        st.subheader("Select League for Best N")
        available_leagues = sorted(list(best_n_dict.keys()))
        selected_league = st.selectbox("League:", available_leagues)
        match_info = {
            'HomeTeam': 'Manual_Entry_Home',
            'AwayTeam': 'Manual_Entry_Away',
            'League': selected_league
        }

    elif mode == "Load Match from Data":
        st.subheader("Select Match")
        
        # Get unique values for filtering
        countries = sorted(df_data['Country'].dropna().unique())
        selected_country = st.selectbox("Filter by Country (Optional):", ["All"] + countries)
        
        # Filter dataframe based on country selection
        filtered_df = df_data if selected_country == "All" else df_data[df_data['Country'] == selected_country]
        
        leagues = sorted(filtered_df['League'].dropna().unique())
        selected_league = st.selectbox("League:", leagues)
        
        # Filter by league
        filtered_df = filtered_df[filtered_df['League'] == selected_league]
        
        home_teams = sorted(filtered_df['HomeTeam'].dropna().unique())
        away_teams = sorted(filtered_df['AwayTeam'].dropna().unique())
        
        selected_home_team = st.selectbox("Home Team:", home_teams)
        selected_away_team = st.selectbox("Away Team:", away_teams)
        
        # Find the specific match
        match_row = filtered_df[
            (filtered_df['HomeTeam'] == selected_home_team) & 
            (filtered_df['AwayTeam'] == selected_away_team)
        ]
        
        if not match_row.empty:
            match_row = match_row.iloc[0] # Take the first match if multiple
            xg_home_h2h = match_row['XG_Home_H2H']
            xg_away_h2h = match_row['XG_Away_H2H']
            selected_league = match_row['League']
            match_info = {
                'Country': match_row.get('Country', 'N/A'),
                'League': match_row['League'],
                'Date': match_row.get('Date', 'N/A'),
                'Time': match_row.get('Time', 'N/A'),
                'HomeTeam': match_row['HomeTeam'],
                'AwayTeam': match_row['AwayTeam'],
                'XG_Home_H2H': xg_home_h2h,
                'XG_Away_H2H': xg_away_h2h
            }
            # Try to get actual result if available
            if 'FTR' in match_row:
                match_info['Actual_Result'] = match_row['FTR']
                if 'FTHG' in match_row and 'FTAG' in match_row:
                    match_info['Actual_Score'] = f"{match_row['FTHG']}-{match_row['FTAG']}"
            
        else:
            st.warning("Match not found with the selected criteria.")
            return # Stop execution if no match is found

    # --- Perform Prediction ---
    if xg_home_h2h is not None and xg_away_h2h is not None and selected_league:
        st.header("Prediction Results")

        # Display match info
        if match_info:
            st.subheader("Match Information")
            info_df = pd.DataFrame(list(match_info.items()), columns=['Attribute', 'Value'])
            st.table(info_df)

        # Get best N for the selected league
        st.subheader("Best N Values Used")
        if selected_league in best_n_dict:
            league_best_ns = best_n_dict[selected_league]
            best_n_ou = league_best_ns.get('Best_N_OU', 5) # Default to 5 if not found
            best_n_hda_s = league_best_ns.get('Best_N_HDA_Simple', 5)
            best_n_hda_w = league_best_ns.get('Best_N_HDA_Weighted', 5)
            
            best_n_df = pd.DataFrame({
                'Market': ['Over/Under 2.5', 'H/D/A (Simple Sum)', 'H/D/A (Weighted Sum)'],
                'Best N': [best_n_ou, best_n_hda_s, best_n_hda_w]
            })
            st.table(best_n_df)
        else:
            st.warning(f"Best N data not found for league: {selected_league}. Using defaults (N=5).")
            best_n_ou, best_n_hda_s, best_n_hda_w = 5, 5, 5

        # --- Calculate Scores ---
        with st.spinner('Calculating scores based on H2H XG...'):
            # Recalculate scores based on input XG for both modes
            # This ensures consistency and avoids issues with pre-calculated data format
            scores_lists_n1_to_25 = calculate_scores_method_a_h2h_cached(xg_home_h2h, xg_away_h2h, N_MAX_STORED)

        # --- Make Predictions ---
        st.subheader("Predictions")

        # 1. Over/Under 2.5
        # Get the top N scores for OU prediction
        ou_scores_list_of_dicts = scores_lists_n1_to_25[best_n_ou - 1] # Index 0 is N=1
        # Convert list of dicts to list of tuples for prediction function
        ou_scores_probs_tuples = [((s['score'][0], s['score'][1]), s['prob'] * 100) for s in ou_scores_list_of_dicts]
        pred_ou = predict_over_under_n(ou_scores_probs_tuples)
        st.write(f"**Over/Under 2.5 Prediction (N={best_n_ou}):** {pred_ou}")
        # Show top scores used for OU (format correctly from the dict)
        ou_display = [f"{s['score'][0]}-{s['score'][1]} ({s['prob']*100:.2f}%)" for s in ou_scores_list_of_dicts]
        st.write(f"Scores used (N={best_n_ou}): {', '.join(ou_display)}")

        # 2. H/D/A Simple
        hda_s_scores_list_of_dicts = scores_lists_n1_to_25[best_n_hda_s - 1]
        hda_s_scores_probs_tuples = [((s['score'][0], s['score'][1]), s['prob'] * 100) for s in hda_s_scores_list_of_dicts]
        pred_hda_s = predict_hda_simple_n(hda_s_scores_probs_tuples)
        st.write(f"**H/D/A Prediction (Simple Sum, N={best_n_hda_s}):** {pred_hda_s}")
        # Show top scores used for HDA Simple
        hda_s_display = [f"{s['score'][0]}-{s['score'][1]} ({s['prob']*100:.2f}%)" for s in hda_s_scores_list_of_dicts]
        st.write(f"Scores used (N={best_n_hda_s}): {', '.join(hda_s_display)}")

        # 3. H/D/A Weighted
        hda_w_scores_list_of_dicts = scores_lists_n1_to_25[best_n_hda_w - 1]
        hda_w_scores_probs_tuples = [((s['score'][0], s['score'][1]), s['prob'] * 100) for s in hda_w_scores_list_of_dicts]
        pred_hda_w = predict_hda_weighted_n(hda_w_scores_probs_tuples)
        st.write(f"**H/D/A Prediction (Weighted Sum, N={best_n_hda_w}):** {pred_hda_w}")
        # Show top scores used for HDA Weighted
        hda_w_display = [f"{s['score'][0]}-{s['score'][1]} ({s['prob']*100:.2f}%)" for s in hda_w_scores_list_of_dicts]
        st.write(f"Scores used (N={best_n_hda_w}): {', '.join(hda_w_display)}")

    else:
        st.info("Please enter XG values and select a league, or load a match to see predictions.")

if __name__ == "__main__":
    main()