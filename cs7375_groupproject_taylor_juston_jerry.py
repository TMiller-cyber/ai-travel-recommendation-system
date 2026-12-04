# Import libraries
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics.pairwise import cosine_similarity
import sys
from google import genai
from google.genai.types import GenerateContentConfig, HarmCategory, HarmBlockThreshold

# Gemini API Key for Generative AI itinerary
GEMINI_API_KEY = "AIzaSyCgTLweRTOs6JF41YcJ5owlbpDSG0A9ApM"

# User Input Data
def get_user_inputs():
    """
    Collects user preferences interactively, including the number of vacation days.
    """
    print("\n========================================================================")
    print("Hi👋, I am your personalized 'AI Travel Agent'🤖. It's very nice to meet you.")
    print("\nI was developed by Taylor Miller, Jerry Oscar, and Juston Bryant"
          "\nfor 🎓Kennesaw State University's🎓 CS7375 - Artificial Intelligence course "
          "\ninstructed by Dr. Martin Brown.")
    print("\nI'm super excited to help plan your dream vacation🛫. Let's get started with a few questions.👍")
    print("========================================================================")

    # 1. Name
    name = input("👋What is your name?: ")
    print(f"Very nice to meet you, {name}.🤝\n")

    # 2. Budget Level (used for the rule-based penalty)
    budget_options = ['Low', 'Medium', 'High']
    while True:
        budget_level = input(f"💰What is your budget level? ({'/'.join(budget_options)}): ").strip().title()
        if budget_level in budget_options:
            break
        print(f"Invalid option. Please choose from: {', '.join(budget_options)}")

    print("Got it. We will plan a", budget_level.lower(), "budget vacation.💰🛫\n")

    # 3. Preferred Activity (Dominant_Type)
    activity_options = ['adventure', 'historical', 'religious', 'nature', 'beach', 'sightseeing']
    while True:
        activity = input(f"What is your preferred vacation activity? ({'/'.join(activity_options)}): ").strip().lower()
        if activity in activity_options:
            break
        print(f"Invalid option. Please choose from: {', '.join(activity_options)}")

    print("👍Got it. Let's plan a memorable", activity, "vacation for you.😎\n")

    # 4. Travel Month (Peak_Season)
    season_options = ['spring', 'summer', 'autumn', 'winter']
    while True:
        month = input(f"Which season do you plan to travel?🌻☀️🍂❄️ ({'/'.join(season_options)}): ").strip().lower()
        if month in season_options:
            break
        print(f"Invalid option. Please choose from: {', '.join(season_options)}")

    print("👍Great choice! The", month, "season has much to offer.\n")

    # 5. Climate Preference (Climate_Band)
    climate_options = ['Cool', 'Temperate', 'Warm', 'Subtropical', 'Cold']
    while True:
        climate = input(f"What is your preferred vacation climate? ({'/'.join(climate_options)}): ").strip().title()
        if climate in climate_options:
            break
        print(f"Invalid option. Please choose from: {', '.join(climate_options)}")

    print("👍Nice! There's something special about a", climate.lower(), "climate.\n")

    # 6. Number of Days
    while True:
        try:
            duration = int(input("How many days do you plan to stay? (Ex: 7): "))
            if duration > 0:
                break
            print("Vacation duration must be a positive number of days.")
        except ValueError:
            print("Invalid input. Please enter a whole number for the number of days.")
    print("👍Got it. Let's plan for a", duration, "day vacation.\n")

    # 7. Budget for Generative AI Context
    hotel_budget = input("💰Enter your average Per-Night Hotel Budget (USD, ex: 150): ")
    tourist_budget = input("💰Enter your average Per-Day Tourist Budget (USD, ex: 75): ")

    print("Got it! We will work within this budget.")

    user_inputs = {
        'Name': name,
        'Budget_Level': budget_level,
        'Preferred_Activity': activity,
        'Travel_Month': month,
        'Climate_Preference': climate,
        'Duration_Days': duration,
        'Hotel_Budget_Context': hotel_budget,
        'Tourist_Budget_Context': tourist_budget
    }
    return user_inputs


# AI/ML Recommendation Algorithm
class DestinationRanker:
    """
    Implements the hybrid recommendation model: Final Score = (0.6 * S_ml) + (0.4 * W_rule).
    """

    def __init__(self, data_path="destinations_clustered_final.csv"):
        self.df = pd.read_csv(data_path)
        self.encoder = None

        self.target_features = [
            'Avg_Hotel_Cost_norm', 'Tourist_Avg_Cost_norm',
            'Climate_Band', 'Dominant_Type', 'Peak_Season', 'Cluster'
        ]

        self.output_cols = ['City', 'Country', 'Final_Score', 'S_ml', 'W_rule',
                            'Climate_Band', 'Dominant_Type', 'Avg_Hotel_Cost_norm',
                            'Avg_Hotel_Cost', 'Cluster']

        self._preprocess_data()

    def _preprocess_data(self):
        """Prepares data by selecting features and applying one-hot encoding/scaling."""
        categorical_features = ['Climate_Band', 'Dominant_Type', 'Peak_Season', 'Cluster']
        numerical_features = ['Avg_Hotel_Cost_norm', 'Tourist_Avg_Cost_norm']

        self.encoder = ColumnTransformer(
            transformers=[
                ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
                ('num', StandardScaler(), numerical_features)
            ],
            remainder='drop',
            verbose_feature_names_out=False
        )
        self.encoded_features = self.encoder.fit_transform(self.df[self.target_features])

    def _create_user_profile(self, inputs):
        """Converts user inputs into a feature vector for Cosine Similarity."""

        user_data = {
            'Avg_Hotel_Cost_norm': self.df['Avg_Hotel_Cost_norm'].median(),
            'Tourist_Avg_Cost_norm': self.df['Tourist_Avg_Cost_norm'].median(),
            'Climate_Band': inputs.get('Climate_Preference', self.df['Climate_Band'].mode()[0]),
            'Dominant_Type': inputs.get('Preferred_Activity', self.df['Dominant_Type'].mode()[0]),
            'Peak_Season': inputs.get('Travel_Month', self.df['Peak_Season'].mode()[0]),
            'Cluster': self.df['Cluster'].mode()[0]
        }
        user_df = pd.DataFrame([user_data])[self.target_features]

        user_vector = self.encoder.transform(user_df)
        return user_vector

    def _calculate_s_ml(self, user_vector):
        """Calculates the Machine Learning Score (S_ml) using Cosine Similarity."""
        similarity_scores = cosine_similarity(user_vector, self.encoded_features)
        S_ml = similarity_scores[0]
        S_ml_norm = (S_ml - S_ml.min()) / (S_ml.max() - S_ml.min())
        return S_ml_norm

    def _calculate_w_rule(self, s_ml_df, inputs):
        """Calculates the Rule-Based Score (W_rule) based on logic."""
        w_rule = pd.Series(1.0, index=s_ml_df.index)

        # Rule 1: Significant 50% Penalty for mismatching the Dominant_Type
        mismatch_mask = (s_ml_df['Dominant_Type'] != inputs.get('Preferred_Activity', 'adventure'))
        w_rule[mismatch_mask] *= 0.5

        # Rule 2: Moderate 10% Cost Control Penalty (Low budget + High Cost)
        if inputs.get('Budget_Level', 'Medium') == 'Low':
            cost_threshold = self.df['Avg_Hotel_Cost_norm'].quantile(0.75)
            drop_mask = (s_ml_df['Avg_Hotel_Cost_norm'] > cost_threshold)
            w_rule[drop_mask] *= 0.1

        # Rule 3: Small 5% Bonus for matching the dominant cluster
        mode_cluster = self.df['Cluster'].mode()[0]
        cluster_match_mask = (s_ml_df['Cluster'] == mode_cluster)
        w_rule[cluster_match_mask] *= 1.05

        return w_rule.clip(upper=1.0)

    def recommend(self, inputs, top_n=3):
        """Generates the top N travel recommendations based on the hybrid model."""
        user_vector = self._create_user_profile(inputs)

        # 1. Calculate S_ml
        s_ml_scores_np = self._calculate_s_ml(user_vector)
        self.df['S_ml'] = pd.Series(s_ml_scores_np, index=self.df.index)

        # 2. Calculate W_rule
        w_rule_scores = self._calculate_w_rule(self.df, inputs)
        self.df['W_rule'] = w_rule_scores

        # 3. Calculate Final Score (Hybrid Model)
        self.df['Final_Score'] = (0.6 * self.df['S_ml']) + (0.4 * self.df['W_rule'])

        # 4. Rank and select Top N
        ranked_df = self.df.sort_values(by='Final_Score', ascending=False).head(top_n)

        return ranked_df[self.output_cols]


# Gemini Generative AI Itinerary
class ItineraryGenerator:
    """
    Uses the Google Gemini API to generate a personalized itinerary.
    """

    def __init__(self, api_key):
        if not api_key:
            raise ValueError("API Key is missing.")
        self.client = genai.Client(api_key=api_key)
        self.model_name = 'gemini-2.5-flash'

    def generate_itinerary(self, destination, user_profile):
        """
        Generates a day-by-day itinerary using the Gemini API.
        The duration is pulled from user_profile['Duration_Days'].
        """
        city = destination['City']
        country = destination['Country']
        activity = user_profile.get('Preferred_Activity', 'sightseeing')
        budget = user_profile.get('Budget_Level', 'Medium')
        hotel_budget = user_profile.get('Hotel_Budget_Context', '100')
        tourist_budget = user_profile.get('Tourist_Budget_Context', '50')
        duration_days = user_profile.get('Duration_Days', 5)

        # Construct the detailed prompt
        prompt = f"""
        Generate a detailed and engaging {duration_days}-day travel itinerary for {city}, {country}.
        The user, {user_profile.get('Name', 'Traveler')}, has the following preferences:

        - * Primary Activity/Theme: {activity.title()}
        - * Travel Season: {user_profile.get('Travel_Month', 'Any')}
        - * Budget Level: {budget} (Approximate per-night hotel budget: ${hotel_budget}, per-day tourist budget: ${tourist_budget})
        - * Destination Profile: {destination['Dominant_Type']} climate with {destination['Climate_Band']} weather.

        The itinerary must focus on activities related to the user's primary theme, providing a unique day-by-day plan for {duration_days} days. 
        Ensure the language is positive and encouraging and use clear markdown formatting. Include emojis in response.
        Limit lines to 100 characters. Ensure itinerary output is in English.
        """

        # Configure safety settings
        config = GenerateContentConfig(
            temperature=0.7,
            system_instruction="You are a brilliant and creative travel agent who specializes in personalized itineraries.",
            safety_settings=[
                genai.types.SafetySetting(
                    category=HarmCategory.HARM_CATEGORY_HARASSMENT,
                    threshold=HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                ),
            ]
        )

        # Actual Gemini API Call
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=config
        )

        return response.text


# Execute Script
if __name__ == "__main__":
    print("AI Project - Travel Destination Recommendation System")

    # 1: User Inputs
    user_inputs = get_user_inputs()
    duration = user_inputs.get('Duration_Days', 5)

    # 2: AI/ML Algorithm (Determine Optimal Destinations)
    print("\n----------------------------------------------------")
    print(
        "Processing machine learning algorithms... ")
    try:
        ranker = DestinationRanker()
        top_recommendations = ranker.recommend(user_inputs, top_n=3)

        print("\n-------------- Top 3 Recommendations ---------------")
        # Display the ranked results for user selection
        print(top_recommendations[['City', 'Country', 'Final_Score', 'S_ml', 'W_rule']].to_string(index=False,
                                                                                                  float_format="%.3f").upper())
        print("\nFinal Score = (0.6 * S_ml) + (0.4 * W_rule)")

        # User pick 1 of 3 destinations
        while True:
            try:
                user_pick = int(input("\nWhich option would you like? [1-3]: "))
                if 1 <= user_pick <= 3:
                    break
                print("Invalid option. Please choose 1, 2, or 3.")
            except ValueError:
                print("Invalid input. Please enter a number.")

        if not top_recommendations.empty:
            # Select the chosen destination row
            top_pick = top_recommendations.iloc[user_pick - 1]

            # 3: Gemini Generative AI Itinerary
            print("\n----------------------------------------------------")
            print(f"## Step 2: Generating Your Personalized {duration}-Day Itinerary using Generative AI (Gemini)")

            generator = ItineraryGenerator(GEMINI_API_KEY)
            itinerary = generator.generate_itinerary(top_pick, user_inputs)

            # Print itinerary results
            print("\n=======================================================")
            print(f"🎉✈️️ Your Personalized Travel Recommendation, {user_inputs.get('Name', 'Traveler')}! ️️✈️🎉")
            print("=======================================================")

            print("\n--- Detailed Itinerary ---")
            print(itinerary)

        else:
            print("\nNo destinations matched the criteria.")

    # Error Handling
    except FileNotFoundError:
        print(
            f"\nFATAL ERROR: Could not find the file 'destinations_clustered_final.csv'. Please ensure it is in the same directory.")
        sys.exit(1)
    except Exception as e:
        print(f"\nFATAL ERROR during ML or Generative AI execution: {e}")
        print("Please check the following:")
        print(
            "1. All required Python packages are installed: 'google-genai', 'pandas', 'scikit-learn'. (Run: pip install google-genai pandas scikit-learn)")
        print("2. Your internet connection is active.")
        sys.exit(1)