#load dataset
import pandas as pd 
data = pd.read_csv("Dataset/instacart_processed.csv")
print(data.head())
#shape 
print("\nShape:",data.shape)
#Columns 
print("\nColumns:")
print(data.columns)
#Information 
print("\nInformation:")
print(data.info()) 
#Missing value 
print("\nMissing Values:")
print(data.isnull().sum())
#statistics
print("\nStastistical Summary:")
print(data.describe())

#unique values
print("\nUnique Users:",data["user_id"].nunique())
print("Unique Products:",data["product_id"].nunique())
print("Unique Departments:",data["department"].nunique())
print("Unique Aisles:",data["aisle"].nunique())

print("\nTop 10 Mostr Purchased Products:")
top_products = data["product_name"].value_counts().head(10)
print(top_products)

# Bar graph 
import matplotlib.pyplot as plt 
top_products = data["product_name"].value_counts().head(10)
plt.figure(figsize =(10,5))
top_products.plot(kind = "bar")
plt.title("Top 10 Most purchased products")
plt.xlabel("product name")
plt.ylabel("Number of Purchases")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("Outputs/top_10_products.png")
plt.show()

#Department analysis
department_count = data["department"].value_counts()
print(department_count)
import matplotlib.pyplot as plt
top_departments = data["department"].value_counts().head(10)
plt.figure(figsize=(10,5))
top_departments.plot(kind = "bar")
plt.title("Top 10 Departments")
plt.xlabel("Department")
plt.ylabel("Number of Products")
plt.xticks(rotation = 45)
plt.tight_layout()
plt.show()

#pie chart
print(data["reordered"].value_counts())
data["reordered"].value_counts().plot(
    kind ="pie",
    autopct = "%1.1f%%",
    figsize =(5,5)
)
plt.title("Reordered vs Not Reordered")
plt.ylabel(" ") # to remove y-axis label 
plt.show()

# product matrix
user_product = data.pivot_table(
    index ="user_id",
    columns = "product_name",
    values = "reordered",
    fill_value = 0
)

#cosine similarity 
print(user_product.head())

from sklearn.metrics.pairwise import cosine_similarity
user_similarity = cosine_similarity (user_product)
print(user_similarity)

similarity_df = pd.DataFrame(
    user_similarity,
    index = user_product.index,
    columns = user_product.index
)
print(similarity_df.head())

#similar users 
def similar_users(user_id):
    similar = similarity_df[user_id].sort_values(ascending = False)
    print(f"\nTop 5 users similar to User{user_id}:")
    print(similar.head(6))

similar_users(1)
print(data["user_id"].head())

#popular products 
popular_products = data["product_name"].value_counts().head(5)

#recommendation function
def recommend_products(user_id,n_recommendations = 5):
#cold start problem
    if user_id not in similarity_df.index:
        print(f"\nNew user{user_id} detected.")
        print("Recommended popular products:")
        print(popular_products)
        return

#similar users
    similar_users = similarity_df[user_id].sort_values(ascending =False)[1:6]
    similar_user_data = data[data["user_id"].isin(similar_users.index)]
    recommendations = similar_user_data["product_name"].value_counts().head(n_recommendations)
    print(f"\nTop {n_recommendations} Recommended products for user {user_id}:")
    print(recommendations)


recommend_products(1)
print(data["user_id"].unique()[:10])

# recommendation system 
print("Number of users:",data["user_id"].nunique())
print("Number of products:",data ["product_name"].nunique())
print("Total Ratings:",len(data))
recommend_products(1)
recommend_products(2)
recommend_products(3)

#visualization
import matplotlib.pyplot as plt
top_products = data["product_name"].value_counts().head(10)
plt.figure(figsize = (10,5))
plt.bar(top_products.index,top_products.values)
plt.title("Top 10 Most Purchased Products")
plt.xlabel("Product Name")
plt.ylabel("Purchase Count")
plt.xticks(rotation = 90)
plt.tight_layout()
plt.show()


print("\nProject Executed Successfully!")
print("Retail Recommendation System Completed.")