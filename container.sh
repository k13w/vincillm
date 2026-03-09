container run \
  --name vincillmrag \
  -p 5439:5432 \
  -e POSTGRES_USER=vincillm \
  -e POSTGRES_PASSWORD=vincillm \
  -e POSTGRES_DB=vincillm \
  -d \
  pgvector/pgvector:pg16