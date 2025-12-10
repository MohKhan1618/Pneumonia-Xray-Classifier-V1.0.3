# Stage 1: Build Stage - Use a secure, slim Python base image
FROM python:3.9-slim

# Set environment variables for non-buffered Python output (good for logs)
ENV PYTHONUNBUFFERED 1

# Define the working directory inside the container
ENV APP_HOME /app
WORKDIR $APP_HOME

# Copy the requirements file first. This makes subsequent builds faster if only code changes.
COPY requirements.txt .

# Install application dependencies. This step will use your long, frozen list of dependencies.
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code, including your 'app/' directory and model files.
COPY . $APP_HOME

# Expose the port Uvicorn will listen on (GCP recommends using 8080 as the default listener port).
EXPOSE 8080

# Command to run the Uvicorn server when the container starts.
# We are telling Uvicorn to listen on the container's port 8080.
# The Uvicorn module path is app.api.main:app
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8080"]