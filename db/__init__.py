from db.mongo import MongoRepository
from core.config import Config

repo = MongoRepository(Config.MONGO_URI, Config.MONGO_DB)
