FROM node:20-slim

WORKDIR /workspace/frontend

# ---- Install dependencies first (cached layer, same trick as backend) ----
COPY package.json package-lock.json ./
RUN npm ci
#   ↑ "npm ci" = clean install from lockfile. Stricter than "npm install".
#     Guarantees reproducible builds (everyone gets identical versions).

# ---- Copy the rest of the frontend code ----
COPY . .

EXPOSE 5173

# --host 0.0.0.0 = listen on all interfaces (not just container's localhost)
# Without this, Vite only listens inside the container = unreachable from browser
CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0"]