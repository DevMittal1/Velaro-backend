from repositories.db_repository import MongoRepository
from config import Config

repo = MongoRepository(Config.MONGO_URI, Config.MONGO_DB)
