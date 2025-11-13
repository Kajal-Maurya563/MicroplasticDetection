# Microplastic Detection System

## Overview

This is a web-based microplastic detection system that allows users to upload images and receive AI-powered analysis results. The application features a clean, modern frontend built with HTML/CSS and powered by Flask on the backend. The interface uses a beautiful purple-to-violet gradient theme with centered card layouts, soft shadows, and responsive design that works seamlessly across desktop and mobile devices.

## User Preferences

Preferred communication style: Simple, everyday language.

## Recent Changes (November 13, 2025)

**Complete Frontend Implementation**:
- Created modern HTML/CSS frontend with four templates (layout.html, index.html, result.html, architecture.html)
- Implemented responsive design with light blue/purple gradient theme
- Added file upload form with image-only validation
- Created result display page showing uploaded images and detection predictions
- Added architecture page with placeholder diagram and system components overview
- Added header navigation (Home, Architecture) for easy page access
- Configured Flask app with secure file handling
- Set up workflow to run on port 5000
- Added .gitignore for Python projects

## System Architecture

### Frontend Architecture

**Technology Stack**: HTML templates with Jinja2 templating engine, vanilla CSS

**Design Pattern**: Server-side rendering using Flask's template system
- **Rationale**: Simplifies deployment and reduces client-side complexity. Server-side rendering provides immediate page loads without requiring JavaScript frameworks.
- **Layout Structure**: Base template (`layout.html`) with template inheritance for consistent header/footer across pages
- **Pages**: Two main views - upload form (`index.html`) and results display (`result.html`)

**Styling Approach**: Custom CSS with gradient backgrounds and card-based UI
- **Visual Design**: Purple-to-violet gradient background (`#667eea` to `#764ba2`) with white cards featuring soft shadows
- **Card Layout**: Centered cards with 20px border radius, 3rem padding, and animated fade-in effects
- **Typography**: Segoe UI font family for modern, clean appearance
- **Interactive Elements**: Buttons with gradient backgrounds, hover effects, and smooth transitions
- **Responsive Design**: Mobile-first approach with flexbox layout, breakpoint at 768px for tablets/phones
- **Accessibility**: Proper semantic HTML, clear visual hierarchy, and touch-friendly button sizes

**Template Structure**:
- **layout.html**: Base template with header (logo + tagline + navigation), main content area, and footer
- **index.html**: Upload page with file input, custom styled drag-area, and submit button
- **result.html**: Results page displaying uploaded image and detection prediction with "Go Back" button
- **architecture.html**: Architecture overview page with diagram and key components grid

**Navigation**:
- Header navigation bar with links to Home and Architecture pages
- Responsive navigation that stacks vertically on mobile devices
- Hover effects for better user experience

### Backend Architecture

**Framework**: Flask (Python web framework)
- **Rationale**: Lightweight and flexible, perfect for prototyping ML-integrated web applications. Easy to extend with additional routes and functionality.

**Application Structure**: Single-file application (`app.py`)
- **Current Approach**: All routes and logic in one file
- **Pros**: Simple to understand and modify for small applications
- **Cons**: Will need refactoring into blueprints/modules as the application grows

**File Upload Handling**:
- **Max Upload Size**: 16MB limit to prevent abuse
- **Allowed Formats**: PNG, JPG, JPEG, GIF, BMP, WEBP
- **Storage**: Files saved to `static/uploads/` directory with secure filenames
- **Security**: `secure_filename()` function prevents directory traversal attacks
- **Validation**: Multiple checks for file presence, filename validity, and extension whitelist

**Routing Structure**:
- `GET /` - Upload form page (renders index.html)
- `GET /architecture` - System architecture page (renders architecture.html)
- `POST /predict` - Handles file upload, saves image, returns detection results (renders result.html)

**Error Handling**:
- Redirects to index page on missing file, empty filename, or invalid file type
- Graceful fallbacks for all error conditions

### Data Storage

**Current Implementation**: Filesystem-based storage for uploaded images
- **Location**: `static/uploads/` directory (auto-created on startup)
- **Rationale**: Simple approach suitable for prototype phase; uploaded images are directly accessible via static file serving
- **Limitation**: No persistent storage of results or user data; images accumulate without cleanup mechanism

**No Database Currently**: Application is stateless with no user accounts or historical data storage
- **Future Consideration**: Database integration would enable features like user sessions, detection history, result archiving, and analytics

### ML Model Integration

**Current State**: Placeholder prediction logic
- **Mock Result**: Returns hardcoded "Microplastic detected with 87.3% confidence"
- **Integration Point**: The `predict()` route function is where actual ML model inference should be added

**Expected Architecture**:
- Load pre-trained model (TensorFlow, PyTorch, or scikit-learn)
- Preprocess uploaded image (resize, normalize)
- Run inference and extract predictions
- Format results for display

### Configuration Management

**Environment Variables**:
- `SESSION_SECRET`: Flask secret key (defaults to 'dev-secret-key' for development)
- **Rationale**: Separates sensitive configuration from code; supports different settings across environments

**Hardcoded Configuration**:
- Upload folder path: `static/uploads`
- File size limits: 16MB
- Allowed file extensions: PNG, JPG, JPEG, GIF, BMP, WEBP
- Server binding: `0.0.0.0:5000` (allows external access)
- **Alternative Considered**: External configuration file (config.py or .env) would be better for production deployments

### Workflow Configuration

**Development Server**: Flask development server
- **Command**: `python app.py`
- **Port**: 5000 (required for Replit webview)
- **Host**: 0.0.0.0 (binds to all interfaces)
- **Debug Mode**: Enabled for development (auto-reload, detailed error pages)
- **Production Note**: Should use production WSGI server (Gunicorn, uWSGI) for deployment

## External Dependencies

### Python Packages

**Flask** (v3.1.2)
- Core framework providing routing, templating, and request handling
- Includes Jinja2 for template rendering

**Werkzeug** (v3.1.3)
- WSGI utility library bundled with Flask
- Used for `secure_filename()` function to sanitize uploaded filenames

**Additional Flask Dependencies**:
- **Jinja2** (v3.1.6): Template engine
- **Click** (v8.3.0): CLI utility
- **ItsDangerous** (v2.2.0): Secure session management
- **MarkupSafe** (v3.0.3): String escaping
- **Blinker** (v1.9.0): Signal support

### Static Assets

**No External CDNs or Libraries**: All styling is custom CSS; no JavaScript frameworks or libraries currently used
- **Consideration**: Future integration might benefit from libraries for image preview, drag-and-drop upload, or progress indicators

### Future ML Dependencies (Not Yet Integrated)

Expected packages for machine learning integration:
- **TensorFlow/Keras** or **PyTorch**: For loading and running trained models
- **NumPy**: Array operations for image preprocessing
- **Pillow (PIL)**: Image manipulation and format conversion
- **OpenCV**: Advanced image preprocessing if needed

### Hosting Requirements

**File System Access**: Requires writable directory for `static/uploads/`

**Port Configuration**: Runs on port 5000 (Replit standard for webview)

**No External Services**: No third-party APIs, cloud storage, or external databases currently integrated
- **Future Consideration**: Could integrate cloud storage (AWS S3, Google Cloud Storage) for scalable image storage

## File Structure

```
.
├── app.py                      # Flask application with routes
├── templates/                  # HTML templates
│   ├── layout.html            # Base template with header/footer
│   ├── index.html             # Upload page
│   ├── result.html            # Results display page
│   └── architecture.html      # System architecture page
├── static/                     # Static assets
│   ├── style.css              # Main stylesheet
│   ├── images/                # Static images (diagrams, logos)
│   └── uploads/               # Uploaded images directory
├── .gitignore                 # Git ignore rules for Python
├── pyproject.toml             # Python project configuration (uv)
└── replit.md                  # This file
```

## Security Features

1. **File Upload Validation**: Only allows image file types (PNG, JPG, JPEG, GIF, BMP, WEBP)
2. **Filename Sanitization**: Uses `secure_filename()` to prevent directory traversal attacks
3. **File Size Limits**: 16MB maximum upload size to prevent abuse
4. **Secret Key Management**: Uses environment variable for Flask secret key
5. **Input Validation**: Multiple checks for file presence and validity before processing

## Future Enhancements

1. **ML Model Integration**: Replace placeholder with actual microplastic detection model
2. **Image Preview**: Add client-side preview before upload
3. **Loading States**: Show spinner/progress during detection
4. **Result History**: Store and display past detection results
5. **Batch Processing**: Support multiple image uploads
6. **Export Results**: Download detection reports as PDF/CSV
7. **User Authentication**: Add user accounts for personalized history
8. **Cloud Storage**: Migrate to cloud storage for scalability
9. **API Endpoints**: RESTful API for programmatic access
10. **Production Server**: Configure Gunicorn for production deployment
