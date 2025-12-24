"""
SQLite database setup for storing detection results and file metadata.
"""

import sqlite3
import os
from datetime import datetime, timedelta
from pathlib import Path
import json


class DeepfakeDatabase:
    """
    SQLite database for storing deepfake detection results.
    """
    
    def __init__(self, db_path='deepfake_detection.db'):
        """
        Initialize database connection.
        
        Args:
            db_path (str): Path to SQLite database file
        """
        self.db_path = db_path
        self.init_db()
    
    def get_connection(self):
        """
        Get database connection.
        
        Returns:
            sqlite3.Connection: Database connection
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def init_db(self):
        """
        Initialize database tables.
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Detection results table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_name TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_path TEXT NOT NULL,
                is_deepfake INTEGER NOT NULL,
                confidence REAL NOT NULL,
                real_confidence REAL NOT NULL,
                fake_confidence REAL NOT NULL,
                processing_time REAL NOT NULL,
                num_frames_analyzed INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                deleted_at TIMESTAMP
            )
        ''')
        
        # File metadata table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS file_metadata (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                detection_id INTEGER UNIQUE,
                file_size_mb REAL NOT NULL,
                duration_seconds REAL,
                resolution_width INTEGER,
                resolution_height INTEGER,
                faces_detected INTEGER,
                metadata_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (detection_id) REFERENCES detections(id)
            )
        ''')
        
        # Upload history table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS uploads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_size_mb REAL NOT NULL,
                upload_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                cleanup_time TIMESTAMP,
                deleted INTEGER DEFAULT 0
            )
        ''')
        
        conn.commit()
        conn.close()
        print(f"Database initialized at {self.db_path}")
    
    def save_detection(
        self,
        file_name,
        file_type,
        file_path,
        is_deepfake,
        confidence,
        real_confidence,
        fake_confidence,
        processing_time,
        num_frames=None
    ):
        """
        Save detection result to database.
        
        Args:
            file_name (str): Name of uploaded file
            file_type (str): 'image' or 'video'
            file_path (str): Path to uploaded file
            is_deepfake (bool): Whether detected as deepfake
            confidence (float): Overall confidence score (0-1)
            real_confidence (float): Confidence for real class (0-1)
            fake_confidence (float): Confidence for fake class (0-1)
            processing_time (float): Processing time in seconds
            num_frames (int): Number of frames analyzed (for videos)
            
        Returns:
            int: Detection ID
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO detections 
            (file_name, file_type, file_path, is_deepfake, confidence, 
             real_confidence, fake_confidence, processing_time, num_frames_analyzed)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            file_name,
            file_type,
            file_path,
            int(is_deepfake),
            float(confidence),
            float(real_confidence),
            float(fake_confidence),
            float(processing_time),
            num_frames
        ))
        
        conn.commit()
        detection_id = cursor.lastrowid
        conn.close()
        
        return detection_id
    
    def save_file_metadata(
        self,
        detection_id,
        file_size_mb,
        duration=None,
        width=None,
        height=None,
        faces_detected=None,
        metadata_dict=None
    ):
        """
        Save file metadata.
        
        Args:
            detection_id (int): ID of associated detection
            file_size_mb (float): File size in MB
            duration (float): Video duration in seconds
            width (int): Video/image width
            height (int): Video/image height
            faces_detected (int): Number of faces detected
            metadata_dict (dict): Additional metadata
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        metadata_json = json.dumps(metadata_dict) if metadata_dict else None
        
        cursor.execute('''
            INSERT INTO file_metadata 
            (detection_id, file_size_mb, duration_seconds, 
             resolution_width, resolution_height, faces_detected, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            detection_id,
            float(file_size_mb),
            duration,
            width,
            height,
            faces_detected,
            metadata_json
        ))
        
        conn.commit()
        conn.close()
    
    def log_upload(self, file_name, file_path, file_type, file_size_mb):
        """
        Log file upload for cleanup tracking.
        
        Args:
            file_name (str): Name of file
            file_path (str): Path to file
            file_type (str): 'image' or 'video'
            file_size_mb (float): File size in MB
            
        Returns:
            int: Upload ID
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO uploads (file_name, file_path, file_type, file_size_mb)
            VALUES (?, ?, ?, ?)
        ''', (file_name, file_path, file_type, float(file_size_mb)))
        
        conn.commit()
        upload_id = cursor.lastrowid
        conn.close()
        
        return upload_id
    
    def get_detection_history(self, limit=50):
        """
        Get detection history.
        
        Args:
            limit (int): Maximum number of records to return
            
        Returns:
            list: List of detection records
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM detections 
            WHERE deleted_at IS NULL
            ORDER BY created_at DESC
            LIMIT ?
        ''', (limit,))
        
        rows = cursor.fetchall()
        conn.close()
        
        return [dict(row) for row in rows]
    
    def get_detection_by_id(self, detection_id):
        """
        Get specific detection record.
        
        Args:
            detection_id (int): Detection ID
            
        Returns:
            dict: Detection record
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT d.*, m.* FROM detections d
            LEFT JOIN file_metadata m ON d.id = m.detection_id
            WHERE d.id = ?
        ''', (detection_id,))
        
        row = cursor.fetchone()
        conn.close()
        
        return dict(row) if row else None
    
    def cleanup_old_files(self, minutes=10):
        """
        Mark files older than specified minutes as deleted.
        
        Args:
            minutes (int): Age threshold in minutes
            
        Returns:
            int: Number of files marked for deletion
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cutoff_time = datetime.now() - timedelta(minutes=minutes)
        
        # Mark uploads as deleted
        cursor.execute('''
            UPDATE uploads SET deleted = 1, cleanup_time = CURRENT_TIMESTAMP
            WHERE deleted = 0 AND upload_time < ?
        ''', (cutoff_time,))
        
        num_deleted = cursor.rowcount
        
        # Optionally mark detections as deleted
        cursor.execute('''
            UPDATE detections SET deleted_at = CURRENT_TIMESTAMP
            WHERE deleted_at IS NULL AND created_at < ?
        ''', (cutoff_time,))
        
        conn.commit()
        conn.close()
        
        return num_deleted
    
    def get_files_to_delete(self, minutes=10):
        """
        Get list of files that should be deleted.
        
        Args:
            minutes (int): Age threshold in minutes
            
        Returns:
            list: List of file paths to delete
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cutoff_time = datetime.now() - timedelta(minutes=minutes)
        
        cursor.execute('''
            SELECT file_path FROM uploads
            WHERE deleted = 0 AND upload_time < ?
        ''', (cutoff_time,))
        
        rows = cursor.fetchall()
        conn.close()
        
        return [row[0] for row in rows]
    
    def get_stats(self):
        """
        Get database statistics.
        
        Returns:
            dict: Statistics
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(*) FROM detections WHERE deleted_at IS NULL')
        total_detections = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(*) FROM detections WHERE is_deepfake = 1 AND deleted_at IS NULL')
        total_deepfakes = cursor.fetchone()[0]
        
        cursor.execute('SELECT AVG(confidence) FROM detections WHERE deleted_at IS NULL')
        avg_confidence = cursor.fetchone()[0]
        
        cursor.execute('''
            SELECT COUNT(*) FROM uploads 
            WHERE deleted = 0
        ''')
        pending_files = cursor.fetchone()[0]
        
        conn.close()
        
        return {
            'total_detections': total_detections,
            'total_deepfakes': total_deepfakes,
            'avg_confidence': round(float(avg_confidence) if avg_confidence else 0, 4),
            'pending_files': pending_files
        }


if __name__ == '__main__':
    # Test database
    db = DeepfakeDatabase()
    
    # Test saving a detection
    detection_id = db.save_detection(
        file_name='test_video.mp4',
        file_type='video',
        file_path='/uploads/test_video.mp4',
        is_deepfake=True,
        confidence=0.95,
        real_confidence=0.05,
        fake_confidence=0.95,
        processing_time=2.5,
        num_frames=10
    )
    
    print(f"Saved detection with ID: {detection_id}")
    
    # Test saving metadata
    db.save_file_metadata(
        detection_id=detection_id,
        file_size_mb=45.2,
        duration=5.0,
        width=1080,
        height=1920,
        faces_detected=1
    )
    
    # Get stats
    stats = db.get_stats()
    print(f"Database stats: {stats}")
    
    # Get history
    history = db.get_detection_history(limit=5)
    print(f"Detection history: {history}")
