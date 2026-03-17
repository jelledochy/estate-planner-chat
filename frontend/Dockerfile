FROM node:20-slim

WORKDIR /workspace/frontend

# Install dependencies from package.json (lockfile can be generated later)
COPY package.json ./
RUN npm install

# Copy app files
COPY . .

EXPOSE 5173

CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0"]
