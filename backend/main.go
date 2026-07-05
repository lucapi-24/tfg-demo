package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"strings"
)

type Response struct {
	Status string `json:"status"`
}

type CompressRequest struct {
	Model   string `json:"model"`
	Quality int    `json:"quality"`
	Image   string `json:"image,omitempty"`
}

type CompressResponse struct {
	Model            string  `json:"model"`
	Quality          int     `json:"quality"`
	CompressionRatio float32 `json:"compression_ratio"`
	PSNR             float32 `json:"psnr"`
}

type Model struct {
	ID   string `json:"id"`
	Name string `json:"name"`
}

type ServiceModel struct {
	Service string  `json:"service"`
	Models  []Model `json:"models"`
}

type HealthStatus struct {
	Service string `json:"service"`
	Port    int    `json:"port"`
	Status  string `json:"status"`
}

// Microservices configuration
var microservices = map[string]int{
	"ai_v2":         8000,
	"ai_v3":         8001,
	"ai_v5":         8002,
	"ai_hyperprior": 8003,
}

// Helper function to call a microservice
func callService(port int, endpoint string, method string, body interface{}) ([]byte, error) {
	url := fmt.Sprintf("http://127.0.0.1:%d%s", port, endpoint)
	var req *http.Request
	var err error

	if method == "POST" && body != nil {
		jsonBody, err := json.Marshal(body)
		if err != nil {
			return nil, err
		}
		req, err = http.NewRequest("POST", url, bytes.NewBuffer(jsonBody))
		if err != nil {
			return nil, err
		}
		req.Header.Set("Content-Type", "application/json")
	} else {
		req, err = http.NewRequest(method, url, nil)
		if err != nil {
			return nil, err
		}
	}

	client := &http.Client{}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("service returned status %d", resp.StatusCode)
	}

	return io.ReadAll(resp.Body)
}

func home(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]string{
		"message":  "Welcome to the Image Compression API with 4 AI Microservices!",
		"services": "ai_v2 (port 8000), ai_v3 (port 8001), ai_v5 (port 8002), ai_hyperprior (port 8003)",
	})
}

func healthCheck(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")

	var statuses []HealthStatus
	for service, port := range microservices {
		status := "unavailable"
		if _, err := callService(port, "/", "GET", nil); err == nil {
			status = "healthy"
		}
		statuses = append(statuses, HealthStatus{
			Service: service,
			Port:    port,
			Status:  status,
		})
	}

	json.NewEncoder(w).Encode(map[string]interface{}{
		"api_status": "running",
		"services":   statuses,
	})
}

// Get all models from all services
func getAllModels(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")

	var allModels []ServiceModel

	for service, port := range microservices {
		respBody, err := callService(port, "/models", "GET", nil)
		if err != nil {
			continue
		}

		var models []Model
		if err := json.Unmarshal(respBody, &models); err != nil {
			continue
		}

		allModels = append(allModels, ServiceModel{
			Service: service,
			Models:  models,
		})
	}

	json.NewEncoder(w).Encode(allModels)
}

// Get models from a specific service
func getModelsFromService(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")

	service := r.URL.Query().Get("service")
	if service == "" {
		http.Error(w, "Missing 'service' query parameter", http.StatusBadRequest)
		return
	}

	port, exists := microservices[service]
	if !exists {
		http.Error(w, fmt.Sprintf("Service '%s' not found. Available: ai_v2, ai_v3, ai_v5, ai_hyperprior", service), http.StatusNotFound)
		return
	}

	respBody, err := callService(port, "/models", "GET", nil)
	if err != nil {
		http.Error(w, fmt.Sprintf("Error contacting service: %v", err), http.StatusBadGateway)
		return
	}

	w.Write(respBody)
}

// Compress using a specific service
func compress(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	service := r.URL.Query().Get("service")
	if service == "" {
		http.Error(w, "Missing 'service' query parameter", http.StatusBadRequest)
		return
	}

	port, exists := microservices[service]
	if !exists {
		http.Error(w, fmt.Sprintf("Service '%s' not found", service), http.StatusNotFound)
		return
	}

	if err := r.ParseMultipartForm(32 << 20); err != nil {
		http.Error(w, "Invalid multipart form data", http.StatusBadRequest)
		return
	}

	if _, ok := r.MultipartForm.File["image"]; !ok {
		http.Error(w, "Missing image file", http.StatusBadRequest)
		return
	}

	var buf bytes.Buffer
	writer := multipart.NewWriter(&buf)

	for key, values := range r.MultipartForm.Value {
		for _, value := range values {
			if err := writer.WriteField(key, value); err != nil {
				http.Error(w, "Failed to write form field", http.StatusInternalServerError)
				return
			}
		}
	}

	for key, files := range r.MultipartForm.File {
		for _, fh := range files {
			src, err := fh.Open()
			if err != nil {
				http.Error(w, "Failed to open uploaded file", http.StatusBadRequest)
				return
			}

			formFile, err := writer.CreateFormFile(key, fh.Filename)
			if err != nil {
				src.Close()
				http.Error(w, "Failed to create form file", http.StatusInternalServerError)
				return
			}

			if _, err := io.Copy(formFile, src); err != nil {
				src.Close()
				http.Error(w, "Failed to copy file data", http.StatusInternalServerError)
				return
			}
			src.Close()
		}
	}

	if err := writer.Close(); err != nil {
		http.Error(w, "Failed to finalize multipart payload", http.StatusInternalServerError)
		return
	}

	targetURL := fmt.Sprintf("http://127.0.0.1:%d/compress", port)
	req, err := http.NewRequest("POST", targetURL, &buf)
	if err != nil {
		http.Error(w, "Failed to create request to microservice", http.StatusInternalServerError)
		return
	}
	req.Header.Set("Content-Type", writer.FormDataContentType())

	client := &http.Client{}
	resp, err := client.Do(req)
	if err != nil {
		http.Error(w, fmt.Sprintf("Error forwarding request: %v", err), http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()

	for header, values := range resp.Header {
		if strings.ToLower(header) == "content-length" {
			continue
		}
		for _, value := range values {
			w.Header().Add(header, value)
		}
	}
	w.WriteHeader(resp.StatusCode)
	if _, err := io.Copy(w, resp.Body); err != nil {
		fmt.Printf("Warning: failed to copy microservice response: %v\n", err)
	}
}

// CORS middleware
func corsMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization")

		// Handle preflight requests
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusOK)
			return
		}

		next.ServeHTTP(w, r)
	})
}

// Compress with all services (parallel compression)
func compressAll(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")

	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var req CompressRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid request body", http.StatusBadRequest)
		return
	}

	results := make(map[string]interface{})

	for service, port := range microservices {
		respBody, err := callService(port, "/compress", "POST", req)
		if err != nil {
			results[service] = map[string]string{"error": err.Error()}
			continue
		}

		var resp CompressResponse
		if err := json.Unmarshal(respBody, &resp); err != nil {
			results[service] = map[string]string{"error": "Failed to parse response"}
			continue
		}

		results[service] = resp
	}

	json.NewEncoder(w).Encode(results)
}

func main() {
	fmt.Println("🚀 Server is running on port 8080...")
	fmt.Println("📡 Connected to 4 microservices:")
	for service, port := range microservices {
		fmt.Printf("   - %s on port %d\n", service, port)
	}

	// Create a ServeMux for routing
	mux := http.NewServeMux()

	// Routes
	mux.HandleFunc("/", home)
	mux.HandleFunc("/health", healthCheck)
	mux.HandleFunc("/models", getAllModels)
	mux.HandleFunc("/models/service", getModelsFromService)
	mux.HandleFunc("/compress", compress)
	mux.HandleFunc("/compress-all", compressAll)

	fmt.Println("\n📍 Available endpoints:")
	fmt.Println("   GET  /                    - Home")
	fmt.Println("   GET  /health              - Health check for all services")
	fmt.Println("   GET  /models              - Get all models from all services")
	fmt.Println("   GET  /models/service?service=<name>  - Get models from specific service")
	fmt.Println("   POST /compress?service=<name>        - Compress with specific service")
	fmt.Println("   POST /compress-all        - Compress with all services")

	// Wrap router with CORS middleware
	handler := corsMiddleware(mux)

	if err := http.ListenAndServe(":8080", handler); err != nil {
		fmt.Printf("Server error: %v\n", err)
	}
}
