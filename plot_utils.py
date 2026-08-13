import matplotlib
# Configurer matplotlib pour tourner en tâche de fond sur un serveur (sans écran)
matplotlib.use('Agg') 
import matplotlib.pyplot as plt

def generate_training_plot(h_loss, h_acc, filename):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Courbe de la perte (Loss)
    ax1.plot(h_loss, color='red', linewidth=2)
    ax1.set_title('Training Loss')
    ax1.set_xlabel('Epochs')
    ax1.grid(True, linestyle='--')
    
    # Courbe de la précision (Accuracy)
    ax2.plot(h_acc, color='blue', linewidth=2)
    ax2.set_title('Training Accuracy (%)')
    ax2.set_xlabel('Epochs')
    ax2.grid(True, linestyle='--')
    
    # Sauvegarde propre du fichier image
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close(fig) # Libère la mémoire RAM du serveur immédiatement
