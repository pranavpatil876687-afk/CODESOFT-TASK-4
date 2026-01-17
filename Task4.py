import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import warnings
warnings.filterwarnings('ignore')

class BollywoodRecommendationSystem:
    """
    A hybrid recommendation system for Bollywood/Indian movies
    combining collaborative and content-based filtering
    """
    
    def __init__(self):
        self.users_data = {}
        self.items_data = {}
        self.ratings_matrix = None
        self.similarity_matrix = None
        self.content_similarity = None
        
    def load_sample_data(self):
        """Load sample Bollywood movie data"""
        
        # Comprehensive Bollywood movies with genres and descriptions
        self.items_data = {
            1: {'title': '3 Idiots', 'genre': 'Comedy Drama', 'year': 2009,
                'description': 'Three friends navigate engineering college challenging the education system',
                'director': 'Rajkumar Hirani', 'stars': 'Aamir Khan, Kareena Kapoor'},
            
            2: {'title': 'Dangal', 'genre': 'Sports Drama Biography', 'year': 2016,
                'description': 'Former wrestler trains his daughters to become world-class wrestlers',
                'director': 'Nitesh Tiwari', 'stars': 'Aamir Khan, Fatima Sana Shaikh'},
            
            3: {'title': 'Dilwale Dulhania Le Jayenge', 'genre': 'Romance Drama', 'year': 1995,
                'description': 'Two young Indians fall in love during European vacation',
                'director': 'Aditya Chopra', 'stars': 'Shah Rukh Khan, Kajol'},
            
            4: {'title': 'Lagaan', 'genre': 'Sports Drama Period', 'year': 2001,
                'description': 'Villagers challenge British officers to cricket match to avoid tax',
                'director': 'Ashutosh Gowariker', 'stars': 'Aamir Khan, Gracy Singh'},
            
            5: {'title': 'Sholay', 'genre': 'Action Adventure Western', 'year': 1975,
                'description': 'Two criminals hired to capture ruthless dacoit terrorizing village',
                'director': 'Ramesh Sippy', 'stars': 'Amitabh Bachchan, Dharmendra'},
            
            6: {'title': 'Kabhi Khushi Kabhie Gham', 'genre': 'Family Drama Romance', 'year': 2001,
                'description': 'Adopted son brings estranged family together',
                'director': 'Karan Johar', 'stars': 'Amitabh Bachchan, Shah Rukh Khan'},
            
            7: {'title': 'Bajrangi Bhaijaan', 'genre': 'Drama Adventure', 'year': 2015,
                'description': 'Man helps mute Pakistani girl reunite with her family',
                'director': 'Kabir Khan', 'stars': 'Salman Khan, Harshaali Malhotra'},
            
            8: {'title': 'Gully Boy', 'genre': 'Musical Drama', 'year': 2019,
                'description': 'Mumbai street rapper rises from slums to success',
                'director': 'Zoya Akhtar', 'stars': 'Ranveer Singh, Alia Bhatt'},
            
            9: {'title': 'PK', 'genre': 'Comedy Drama Sci-Fi', 'year': 2014,
                'description': 'Alien questions religious practices and godmen in India',
                'director': 'Rajkumar Hirani', 'stars': 'Aamir Khan, Anushka Sharma'},
            
            10: {'title': 'Queen', 'genre': 'Comedy Drama', 'year': 2014,
                'description': 'Shy bride goes on solo honeymoon after groom abandons her',
                'director': 'Vikas Bahl', 'stars': 'Kangana Ranaut, Rajkummar Rao'},
            
            11: {'title': 'Zindagi Na Milegi Dobara', 'genre': 'Comedy Drama Adventure', 'year': 2011,
                'description': 'Three friends on bachelor trip discover themselves in Spain',
                'director': 'Zoya Akhtar', 'stars': 'Hrithik Roshan, Farhan Akhtar'},
            
            12: {'title': 'Taare Zameen Par', 'genre': 'Drama', 'year': 2007,
                'description': 'Art teacher helps dyslexic child discover his potential',
                'director': 'Aamir Khan', 'stars': 'Aamir Khan, Darsheel Safary'},
            
            13: {'title': 'Chennai Express', 'genre': 'Action Comedy Romance', 'year': 2013,
                'description': 'Man boards wrong train and meets gangster daughter',
                'director': 'Rohit Shetty', 'stars': 'Shah Rukh Khan, Deepika Padukone'},
            
            14: {'title': 'Barfi!', 'genre': 'Romance Comedy Drama', 'year': 2012,
                'description': 'Mute deaf man and autistic girl find love',
                'director': 'Anurag Basu', 'stars': 'Ranbir Kapoor, Priyanka Chopra'},
            
            15: {'title': 'Rang De Basanti', 'genre': 'Drama', 'year': 2006,
                'description': 'Students transformed while acting in documentary about freedom fighters',
                'director': 'Rakeysh Omprakash Mehra', 'stars': 'Aamir Khan, Siddharth'},
            
            16: {'title': 'Andhadhun', 'genre': 'Thriller Mystery', 'year': 2018,
                'description': 'Blind pianist gets embroiled in mysterious events',
                'director': 'Sriram Raghavan', 'stars': 'Ayushmann Khurrana, Tabu'},
            
            17: {'title': 'Article 15', 'genre': 'Crime Drama Thriller', 'year': 2019,
                'description': 'IPS officer investigates caste-based discrimination and murders',
                'director': 'Anubhav Sinha', 'stars': 'Ayushmann Khurrana, Isha Talwar'},
            
            18: {'title': 'Chak De! India', 'genre': 'Sports Drama', 'year': 2007,
                'description': 'Disgraced hockey player coaches women national team to glory',
                'director': 'Shimit Amin', 'stars': 'Shah Rukh Khan, Vidya Malvade'},
            
            19: {'title': 'Dil Chahta Hai', 'genre': 'Comedy Drama Romance', 'year': 2001,
                'description': 'Three friends navigate love and life in modern India',
                'director': 'Farhan Akhtar', 'stars': 'Aamir Khan, Saif Ali Khan'},
            
            20: {'title': 'Gangs of Wasseypur', 'genre': 'Crime Drama Action', 'year': 2012,
                'description': 'Multi-generational story of coal mafia and revenge',
                'director': 'Anurag Kashyap', 'stars': 'Manoj Bajpayee, Nawazuddin Siddiqui'},
            
            21: {'title': 'Tumbbad', 'genre': 'Horror Fantasy', 'year': 2018,
                'description': 'Man obsessed with ancestral treasure in cursed village',
                'director': 'Rahi Anil Barve', 'stars': 'Sohum Shah, Jyoti Malshe'},
            
            22: {'title': 'URI: The Surgical Strike', 'genre': 'Action War Drama', 'year': 2019,
                'description': 'Based on 2016 Indian Army surgical strikes in Pakistan',
                'director': 'Aditya Dhar', 'stars': 'Vicky Kaushal, Paresh Rawal'},
            
            23: {'title': 'Swades', 'genre': 'Drama', 'year': 2004,
                'description': 'NRI returns to India and works for rural development',
                'director': 'Ashutosh Gowariker', 'stars': 'Shah Rukh Khan, Gayatri Joshi'},
            
            24: {'title': 'Pad Man', 'genre': 'Biography Drama', 'year': 2018,
                'description': 'Man revolutionizes menstrual hygiene in rural India',
                'director': 'R. Balki', 'stars': 'Akshay Kumar, Radhika Apte'},
            
            25: {'title': 'Stree', 'genre': 'Horror Comedy', 'year': 2018,
                'description': 'Small town haunted by female ghost during festival',
                'director': 'Amar Kaushik', 'stars': 'Rajkummar Rao, Shraddha Kapoor'},
            
            26: {'title': 'Kahaani', 'genre': 'Mystery Thriller', 'year': 2012,
                'description': 'Pregnant woman searches for missing husband in Kolkata',
                'director': 'Sujoy Ghosh', 'stars': 'Vidya Balan, Parambrata Chatterjee'},
            
            27: {'title': 'Newton', 'genre': 'Drama Comedy', 'year': 2017,
                'description': 'Government clerk tries to conduct fair elections in conflict zone',
                'director': 'Amit V. Masurkar', 'stars': 'Rajkummar Rao, Pankaj Tripathi'},
            
            28: {'title': 'Raazi', 'genre': 'Thriller Drama Spy', 'year': 2018,
                'description': 'Indian spy marries Pakistani officer during 1971 war',
                'director': 'Meghna Gulzar', 'stars': 'Alia Bhatt, Vicky Kaushal'},
            
            29: {'title': 'Masaan', 'genre': 'Drama', 'year': 2015,
                'description': 'Intertwined stories of love and loss in Varanasi',
                'director': 'Neeraj Ghaywan', 'stars': 'Richa Chadha, Vicky Kaushal'},
            
            30: {'title': 'English Vinglish', 'genre': 'Drama Comedy', 'year': 2012,
                'description': 'Housewife enrolls in English class to gain respect',
                'director': 'Gauri Shinde', 'stars': 'Sridevi, Adil Hussain'}
        }
        
        # Sample user ratings with Indian names
        self.users_data = {
            'Rahul': {1: 5, 3: 5, 9: 4, 12: 5, 15: 4, 19: 5},
            'Priya': {3: 5, 6: 5, 10: 4, 11: 5, 14: 5, 30: 4},
            'Arjun': {2: 5, 4: 4, 5: 5, 18: 5, 20: 4, 22: 5},
            'Sneha': {8: 5, 10: 5, 11: 4, 14: 4, 26: 5, 28: 4},
            'Vikram': {5: 5, 13: 4, 16: 5, 20: 5, 21: 4, 25: 5},
            'Anjali': {1: 4, 7: 5, 12: 5, 23: 4, 24: 5, 27: 4},
            'Karan': {2: 5, 4: 5, 15: 4, 18: 5, 22: 4, 29: 5},
            'Neha': {3: 5, 6: 4, 8: 5, 10: 5, 14: 4, 30: 5}
        }
        
        self._build_matrices()
        print("✓ Bollywood movie database loaded successfully!")
        print(f"✓ {len(self.items_data)} movies available")
        print(f"✓ {len(self.users_data)} users in system\n")
    
    def _build_matrices(self):
        """Build rating and similarity matrices"""
        
        users = list(self.users_data.keys())
        items = list(self.items_data.keys())
        
        self.ratings_matrix = pd.DataFrame(
            index=users,
            columns=items,
            dtype=float
        )
        
        for user, ratings in self.users_data.items():
            for item, rating in ratings.items():
                self.ratings_matrix.loc[user, item] = rating
        
        self.ratings_matrix = self.ratings_matrix.fillna(0)
        
        # Build user-user similarity matrix
        self.similarity_matrix = pd.DataFrame(
            cosine_similarity(self.ratings_matrix),
            index=self.ratings_matrix.index,
            columns=self.ratings_matrix.index
        )
        
        self._build_content_similarity()
    
    def _build_content_similarity(self):
        """Build content-based similarity using TF-IDF"""
        
        items = list(self.items_data.keys())
        content = [
            f"{self.items_data[i]['genre']} {self.items_data[i]['description']} "
            f"{self.items_data[i]['director']} {self.items_data[i]['stars']}"
            for i in items
        ]
        
        tfidf = TfidfVectorizer(stop_words='english')
        tfidf_matrix = tfidf.fit_transform(content)
        
        self.content_similarity = pd.DataFrame(
            cosine_similarity(tfidf_matrix),
            index=items,
            columns=items
        )
    
    def collaborative_filtering(self, user, n_recommendations=5):
        """Recommend movies using collaborative filtering"""
        
        if user not in self.users_data:
            return None
        
        similar_users = self.similarity_matrix[user].sort_values(ascending=False)[1:]
        weighted_ratings = {}
        
        for item in self.items_data.keys():
            if self.ratings_matrix.loc[user, item] > 0:
                continue
            
            weighted_sum = 0
            similarity_sum = 0
            
            for similar_user in similar_users.index[:5]:
                rating = self.ratings_matrix.loc[similar_user, item]
                similarity = similar_users[similar_user]
                
                if rating > 0:
                    weighted_sum += rating * similarity
                    similarity_sum += similarity
            
            if similarity_sum > 0:
                weighted_ratings[item] = weighted_sum / similarity_sum
        
        sorted_items = sorted(weighted_ratings.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:n_recommendations]
    
    def content_based_filtering(self, item_id, n_recommendations=5):
        """Recommend similar movies using content-based filtering"""
        
        if item_id not in self.items_data:
            return None
        
        similar_items = self.content_similarity[item_id].sort_values(ascending=False)[1:]
        top_items = similar_items.head(n_recommendations)
        return [(item, score) for item, score in top_items.items()]
    
    def hybrid_recommendation(self, user, n_recommendations=5, cf_weight=0.5):
        """Hybrid approach combining collaborative and content-based filtering"""
        
        if user not in self.users_data:
            return None
        
        user_ratings = {k: v for k, v in self.users_data[user].items() if v >= 4}
        
        if not user_ratings:
            return self.collaborative_filtering(user, n_recommendations)
        
        cf_recommendations = self.collaborative_filtering(user, 15) or []
        cf_scores = {item: score for item, score in cf_recommendations}
        
        cb_scores = {}
        for fav_item in user_ratings.keys():
            similar_items = self.content_based_filtering(fav_item, 15) or []
            for item, score in similar_items:
                if item not in user_ratings:
                    cb_scores[item] = max(cb_scores.get(item, 0), score)
        
        all_items = set(cf_scores.keys()) | set(cb_scores.keys())
        hybrid_scores = {}
        
        for item in all_items:
            cf_score = cf_scores.get(item, 0)
            cb_score = cb_scores.get(item, 0)
            hybrid_scores[item] = (cf_weight * cf_score) + ((1 - cf_weight) * cb_score)
        
        sorted_items = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:n_recommendations]
    
    def search_by_genre(self, genre):
        """Search movies by genre"""
        results = []
        for item_id, item in self.items_data.items():
            if genre.lower() in item['genre'].lower():
                results.append((item_id, item))
        return results
    
    def search_by_year(self, start_year, end_year=None):
        """Search movies by year range"""
        if end_year is None:
            end_year = start_year
        results = []
        for item_id, item in self.items_data.items():
            if start_year <= item['year'] <= end_year:
                results.append((item_id, item))
        return sorted(results, key=lambda x: x[1]['year'], reverse=True)
    
    def add_user_rating(self, user, item_id, rating):
        """Add or update user rating"""
        
        if user not in self.users_data:
            self.users_data[user] = {}
        
        self.users_data[user][item_id] = rating
        self._build_matrices()
        print(f"✓ Rating added: {user} rated '{self.items_data[item_id]['title']}' with {rating} stars")
    
    def display_recommendations(self, recommendations, title="Recommendations"):
        """Display recommendations in formatted way"""
        
        if not recommendations:
            print("No recommendations available.")
            return
        
        print(f"\n{'='*70}")
        print(f"  {title}")
        print(f"{'='*70}\n")
        
        for i, (item_id, score) in enumerate(recommendations, 1):
            item = self.items_data[item_id]
            print(f"{i}. 🎬 {item['title']} ({item['year']})")
            print(f"   Genre: {item['genre']}")
            print(f"   Director: {item['director']}")
            print(f"   Stars: {item['stars']}")
            print(f"   Story: {item['description']}")
            print(f"   ⭐ Recommendation Score: {score:.3f}")
            print()
    
    def display_search_results(self, results, title="Search Results"):
        """Display search results"""
        
        if not results:
            print("No movies found.")
            return
        
        print(f"\n{'='*70}")
        print(f"  {title}")
        print(f"{'='*70}\n")
        
        for i, (item_id, item) in enumerate(results, 1):
            print(f"{i}. [{item_id}] {item['title']} ({item['year']})")
            print(f"   Genre: {item['genre']} | Director: {item['director']}")
            print(f"   {item['description']}\n")
    
    def get_user_profile(self, user):
        """Display user's rating history"""
        
        if user not in self.users_data:
            print(f"User '{user}' not found.")
            return
        
        print(f"\n{'='*70}")
        print(f"  🎭 {user}'s Bollywood Rating History")
        print(f"{'='*70}\n")
        
        ratings = sorted(self.users_data[user].items(), key=lambda x: x[1], reverse=True)
        for item_id, rating in ratings:
            item = self.items_data[item_id]
            print(f"{'⭐' * int(rating)} {rating}/5 - {item['title']} ({item['year']})")
            print(f"   {item['genre']}\n")


def main():
    """Main function to run the Bollywood recommendation system"""
    
    print("\n" + "="*70)
    print("  🎬 BOLLYWOOD MOVIE RECOMMENDATION SYSTEM 🎭")
    print("="*70)
    print("\nNamaste! Welcome to India's Premier Movie Recommendation Engine")
    print("Discover amazing Bollywood films personalized just for you!\n")
    
    recommender = BollywoodRecommendationSystem()
    recommender.load_sample_data()
    
    while True:
        print("\n" + "-"*70)
        print("MENU:")
        print("1. View all Bollywood movies")
        print("2. Search movies by genre")
        print("3. Search movies by year")
        print("4. View user profile")
        print("5. Get collaborative filtering recommendations")
        print("6. Get content-based recommendations")
        print("7. Get hybrid recommendations (Best! 🌟)")
        print("8. Add a new rating")
        print("9. Exit")
        print("-"*70)
        
        choice = input("\nEnter your choice (1-9): ").strip()
        
        if choice == '1':
            print("\n" + "="*70)
            print("  🎬 COMPLETE BOLLYWOOD MOVIE COLLECTION")
            print("="*70 + "\n")
            for item_id, item in recommender.items_data.items():
                print(f"{item_id}. {item['title']} ({item['year']})")
                print(f"   Genre: {item['genre']} | Director: {item['director']}")
                print(f"   Stars: {item['stars']}")
                print(f"   {item['description']}\n")
        
        elif choice == '2':
            genre = input("\nEnter genre (e.g., Drama, Comedy, Action, Romance, Thriller): ").strip()
            results = recommender.search_by_genre(genre)
            recommender.display_search_results(results, f"{genre} Movies")
        
        elif choice == '3':
            start = int(input("\nEnter start year: "))
            end = input("Enter end year (press Enter for same year): ").strip()
            end = int(end) if end else start
            results = recommender.search_by_year(start, end)
            recommender.display_search_results(results, f"Movies from {start} to {end}")
        
        elif choice == '4':
            user = input("\nEnter username (e.g., Rahul, Priya, Arjun): ").strip()
            recommender.get_user_profile(user)
        
        elif choice == '5':
            user = input("\nEnter username: ").strip()
            n = int(input("Number of recommendations (default 5): ") or 5)
            recommendations = recommender.collaborative_filtering(user, n)
            if recommendations:
                recommender.display_recommendations(
                    recommendations,
                    f"📊 Collaborative Filtering for {user}"
                )
            else:
                print(f"\n⚠️  User '{user}' not found!")
        
        elif choice == '6':
            item_id = int(input("\nEnter movie ID you liked: "))
            n = int(input("Number of recommendations (default 5): ") or 5)
            recommendations = recommender.content_based_filtering(item_id, n)
            if recommendations:
                recommender.display_recommendations(
                    recommendations,
                    f"🎯 Movies Similar to '{recommender.items_data[item_id]['title']}'"
                )
            else:
                print(f"\n⚠️  Movie ID {item_id} not found!")
        
        elif choice == '7':
            user = input("\nEnter username: ").strip()
            n = int(input("Number of recommendations (default 5): ") or 5)
            recommendations = recommender.hybrid_recommendation(user, n)
            if recommendations:
                recommender.display_recommendations(
                    recommendations,
                    f"🌟 Personalized Hybrid Recommendations for {user}"
                )
            else:
                print(f"\n⚠️  User '{user}' not found!")
        
        elif choice == '8':
            user = input("\nEnter username: ").strip()
            item_id = int(input("Enter movie ID: "))
            rating = float(input("Enter rating (1-5): "))
            
            if item_id in recommender.items_data and 1 <= rating <= 5:
                recommender.add_user_rating(user, item_id, rating)
            else:
                print("\n⚠️  Invalid movie ID or rating!")
        
        elif choice == '9':
            print("\n" + "="*70)
            print("  🙏 Dhanyavaad! Thank you for using our system!")
            print("  Happy watching Bollywood movies! 🎬🍿")
            print("="*70 + "\n")
            break
        
        else:
            print("\n⚠️  Invalid choice! Please enter 1-9.")


if __name__ == "__main__":
    main()