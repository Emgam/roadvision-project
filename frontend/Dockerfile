# syntax=docker/dockerfile:1
# RoadVision dashboard: the Vite build served by nginx, which also forwards /api/* to the
# inference API (ROADVISION_API_UPSTREAM), so the browser talks to a single origin.
#
#   docker build -t roadvision-dashboard frontend
FROM node:22-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
RUN npm run build

FROM nginx:stable-alpine
# Read by the official image at start-up: templates/*.template -> conf.d/* with these
# variables filled in (nginx's own $variables are left alone).
ENV ROADVISION_API_UPSTREAM=http://api:8000 \
    ROADVISION_PROXY_MAX_BODY=12m
COPY nginx.conf.template /etc/nginx/templates/default.conf.template
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
