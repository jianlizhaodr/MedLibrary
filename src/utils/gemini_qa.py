"""
Gemini API integration for medical question answering.
"""
import google.generativeai as genai
from typing import Optional
import streamlit as st

class GeminiQA:
    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError("API key cannot be empty.")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-2.5-pro')

    def get_answer(self, question: str, context: str) -> str:
        """
        Get an answer from Gemini API using the provided context.
        """
        prompt = f"""You are a highly knowledgeable medicine instructor. Using the provided medical context, 
        answer the following question. If you cannot find the answer in the context, say so explicitly. Do not make up answers.
        Make sure you use the provided medical context, and provide a very comprehensive, lengthy, detailed answer with clarity.
        
        Context:
        {context}
        
        Question:
        {question}
        
        Answer:"""
        
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Error: Unable to get response from Gemini API - {str(e)}"
