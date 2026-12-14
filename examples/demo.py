from recsyscore import Recommender

model = Recommender("bpr", factors=8).fit({"user": [1, 2, 2], "item": ["a", "a", "b"]})
print(model.recommend(1, k=1))
